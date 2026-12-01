#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
RTX 4070 (8 GB VRAM) İçin Optimize Edilmiş Araç Modeli Eğitim, Test ve Canlı Tahmin Aracı
=========================================================================================
- Omurga (Backbone): ConvNeXt-Small (ImageNet-22k pretrained, 384x384)
- Hızlandırma      : PyTorch AMP (BF16/FP16 Mixed Precision) — 10 araç için ~3-5 dakika
- Değerlendirme    : Test setinde TTA (Test-Time Augmentation) + Hata Matrisi (hata_matrisi.png)
- Canlı Tahmin     : YOLOv11 akıllı kare kırpma + TTA ile Top-3 tahmin

Ek Kurulum (Tek Satır):
    pip install timm torchvision scikit-learn matplotlib

Kullanım:
    1) Eğit ve Test Et:
       python predict.py egit --veri egitim_seti

    2) Tek Fotoğraf Tahmin Et:
       python predict.py tahmin --gorsel ornek_araba.jpg

    3) Klasördeki Tüm Fotoğrafları Tahmin Et:
       python predict.py tahmin --klasor test_fotolari
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import timm
import torch
import torch.nn as nn
from PIL import Image, ImageOps
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from ultralytics import YOLO


# =============================================================================
# SABİTLER (RTX 4070 8 GB VRAM İÇİN DENGELİ VARSAYILANLAR)
# =============================================================================

DEFAULT_MODEL_NAME = "convnext_small.fb_in22k_ft_in1k_384"
DEFAULT_IMG_SIZE = 384
DEFAULT_BATCH_SIZE = 16
DEFAULT_EPOCHS = 25
DEFAULT_LR = 1.5e-4
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
YOLO_VEHICLE_CLASSES = [2, 5, 7]


# =============================================================================
# ORTAK YARDIMCILAR (AYNI KIRPMA + TTA + CİHAZ SEÇİMİ)
# =============================================================================

def get_device_and_amp_dtype() -> Tuple[torch.device, torch.dtype]:
    if torch.cuda.is_available():
        device = torch.device("cuda")
        # RTX 40xx (Ada Lovelace) BF16'yı yerel ve kayıpsız destekler
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return device, amp_dtype
    return torch.device("cpu"), torch.float32


def build_transforms(img_size: int) -> Tuple[transforms.Compose, transforms.Compose]:
    train_tf = transforms.Compose(
        [
            transforms.RandomResizedCrop(
                img_size,
                scale=(0.82, 1.0),
                ratio=(0.90, 1.12),
                interpolation=transforms.InterpolationMode.BICUBIC,
            ),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.04),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            transforms.RandomErasing(p=0.25, scale=(0.02, 0.12)),
        ]
    )
    eval_tf = transforms.Compose(
        [
            transforms.Resize(
                (img_size, img_size),
                interpolation=transforms.InterpolationMode.BICUBIC,
            ),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    return train_tf, eval_tf


def context_aware_square_crop(
    image: Image.Image,
    box_xyxy: Tuple[float, float, float, float],
    target_size: int = 384,
    padding_ratio: float = 0.10,
) -> Image.Image:
    """Eğitim verisi hazırlanırken kullanılan aynı oranı koruyan akıllı kare kırpma."""
    img_w, img_h = image.size
    x1, y1, x2, y2 = box_xyxy
    box_w = max(1.0, x2 - x1)
    box_h = max(1.0, y2 - y1)

    side = max(box_w, box_h) * (1.0 + 2.0 * padding_ratio)
    side_int = max(16, int(round(side)))
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0

    sq_x1 = int(round(cx - side_int / 2.0))
    sq_y1 = int(round(cy - side_int / 2.0))
    sq_x2 = sq_x1 + side_int
    sq_y2 = sq_y1 + side_int

    canvas = Image.new("RGB", (side_int, side_int), (114, 114, 114))
    src_x1, src_y1 = max(0, sq_x1), max(0, sq_y1)
    src_x2, src_y2 = min(img_w, sq_x2), min(img_h, sq_y2)

    if src_x2 > src_x1 and src_y2 > src_y1:
        region = image.crop((src_x1, src_y1, src_x2, src_y2))
        canvas.paste(region, (src_x1 - sq_x1, src_y1 - sq_y1))

    return canvas.resize((target_size, target_size), Image.Resampling.LANCZOS)


def predict_batch_tta(
    model: nn.Module,
    images: torch.Tensor,
    device: torch.device,
    amp_dtype: torch.dtype,
) -> torch.Tensor:
    """Orijinal ve yatay aynalanmış görselin olasılık ortalamasını (TTA) hesaplar."""
    images = images.to(device, non_blocking=True)
    flipped = torch.flip(images, dims=[3])
    use_amp = device.type == "cuda"
    with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
        probs_orig = torch.softmax(model(images), dim=1)
        probs_flip = torch.softmax(model(flipped), dim=1)
    return 0.5 * (probs_orig + probs_flip)


def save_confusion_matrix_plot(
    y_true: List[int],
    y_pred: List[int],
    class_names: List[str],
    out_path: Path,
) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    fig_size = max(8, int(len(class_names) * 0.85))
    fig, ax = plt.subplots(figsize=(fig_size, fig_size))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        ylabel="Gerçek Sınıf",
        xlabel="Tahmin Edilen Sınıf",
        title="Test Seti Hata Matrisi (TTA)",
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=9,
            )

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


# =============================================================================
# 1. EĞİTİM VE TEST MODU
# =============================================================================

def run_training(args: argparse.Namespace) -> None:
    data_dir = Path(args.veri)
    train_dir = data_dir / "train"
    val_dir = data_dir / "val"
    test_dir = data_dir / "test"

    if not train_dir.is_dir() or not val_dir.is_dir():
        raise FileNotFoundError(
            f"'{train_dir}' veya '{val_dir}' klasörü bulunamadı. Önce egitim_veri_hazirlayici.py çalıştırın."
        )

    out_dir = Path(args.cikti)
    out_dir.mkdir(parents=True, exist_ok=True)

    device, amp_dtype = get_device_and_amp_dtype()
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"[Sistem] Cihaz: {gpu_name} | Hassasiyet: {amp_dtype} | Model: {args.model}")

    train_tf, eval_tf = build_transforms(args.boyut)
    train_ds = datasets.ImageFolder(train_dir, transform=train_tf)
    val_ds = datasets.ImageFolder(val_dir, transform=eval_tf)
    class_names = train_ds.classes
    num_classes = len(class_names)

    print(f"[Veri] {num_classes} sınıf | Train: {len(train_ds)} | Val: {len(val_ds)}")
    num_workers = min(4, os.cpu_count() or 0)
    pin = device.type == "cuda"

    train_loader = DataLoader(
        train_ds, batch_size=args.batch, shuffle=True, num_workers=num_workers, pin_memory=pin, drop_last=False
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch, shuffle=False, num_workers=num_workers, pin_memory=pin
    )

    model = timm.create_model(
        args.model,
        pretrained=True,
        num_classes=num_classes,
        drop_path_rate=0.2,
    ).to(device)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epoch, eta_min=1e-6
    )

    use_scaler = device.type == "cuda" and amp_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    best_val_acc = 0.0
    best_model_path = out_dir / "en_iyi_model.pt"
    patience = 6
    no_improve = 0
    start_all = time.time()

    for epoch in range(1, args.epoch + 1):
        ep_start = time.time()
        model.train()
        train_loss_sum = 0.0
        train_correct = 0
        train_total = 0

        for images, targets in train_loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
                logits = model(images)
                loss = criterion(logits, targets)

            if use_scaler:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()

            train_loss_sum += float(loss.item()) * targets.size(0)
            train_correct += int((logits.argmax(dim=1) == targets).sum().item())
            train_total += int(targets.size(0))

        scheduler.step()

        # Validation (TTA ile)
        model.eval()
        val_correct = 0
        val_total = 0
        for images, targets in val_loader:
            probs = predict_batch_tta(model, images, device, amp_dtype)
            preds = probs.argmax(dim=1).cpu()
            val_correct += int((preds == targets).sum().item())
            val_total += int(targets.size(0))

        train_loss = train_loss_sum / max(1, train_total)
        train_acc = 100.0 * train_correct / max(1, train_total)
        val_acc = 100.0 * val_correct / max(1, val_total)
        ep_sec = time.time() - ep_start

        marker = ""
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            no_improve = 0
            torch.save(
                {
                    "model_name": args.model,
                    "img_size": args.boyut,
                    "class_names": class_names,
                    "val_acc": best_val_acc,
                    "state_dict": model.state_dict(),
                },
                best_model_path,
            )
            marker = "  <-- EN İYİ MODEL KAYDEDİLDİ"
        else:
            no_improve += 1

        print(
            f"Epoch {epoch:02d}/{args.epoch:02d} ({ep_sec:4.1f}s) | "
            f"Train Loss: {train_loss:.4f} | Train Acc: %{train_acc:5.2f} | "
            f"Val Acc (TTA): %{val_acc:5.2f}{marker}"
        )

        if no_improve >= patience:
            print(f"[Early Stopping] {patience} epoch boyunca iyileşme olmadı, eğitim sonlandırıldı.")
            break

    total_min = (time.time() - start_all) / 60.0
    print(f"\n[Eğitim Bitti] Süre: {total_min:.1f} dk | En iyi Val Doğruluğu: %{best_val_acc:.2f}")

    # Test Seti Değerlendirmesi
    if test_dir.is_dir():
        test_ds = datasets.ImageFolder(test_dir, transform=eval_tf)
        if len(test_ds) > 0:
            ckpt = torch.load(best_model_path, map_location=device, weights_only=False)
            model.load_state_dict(ckpt["state_dict"])
            model.eval()

            test_loader = DataLoader(
                test_ds, batch_size=args.batch, shuffle=False, num_workers=num_workers, pin_memory=pin
            )
            y_true: List[int] = []
            y_pred: List[int] = []

            for images, targets in test_loader:
                probs = predict_batch_tta(model, images, device, amp_dtype)
                preds = probs.argmax(dim=1).cpu().tolist()
                y_pred.extend(preds)
                y_true.extend(targets.tolist())

            test_acc = 100.0 * sum(a == b for a, b in zip(y_true, y_pred)) / len(y_true)
            print("\n" + "=" * 75)
            print(f"TEST SETİ DOĞRULUĞU (TTA): %{test_acc:.2f} ({len(y_true)} fotoğraf)")
            print("=" * 75)
            print(
                classification_report(
                    y_true,
                    y_pred,
                    labels=list(range(num_classes)),
                    target_names=class_names,
                    zero_division=0,
                )
            )

            cm_path = out_dir / "hata_matrisi.png"
            save_confusion_matrix_plot(y_true, y_pred, class_names, cm_path)
            print(f"[Kaydedildi] Model: {best_model_path}")
            print(f"[Kaydedildi] Hata Matrisi: {cm_path}")


# =============================================================================
# 2. CANLI TAHMİN MODU (YOLOv11 KIRPMA + TTA)
# =============================================================================

def run_prediction(args: argparse.Namespace) -> None:
    ckpt_path = Path(args.agirlik)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Model dosyası bulunamadı: {ckpt_path}")

    device, amp_dtype = get_device_and_amp_dtype()
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model_name: str = ckpt["model_name"]
    img_size: int = int(ckpt["img_size"])
    class_names: List[str] = list(ckpt["class_names"])

    model = timm.create_model(model_name, pretrained=False, num_classes=len(class_names)).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    yolo = YOLO("yolo11n.pt")
    _, eval_tf = build_transforms(img_size)

    image_paths: List[Path] = []
    if args.gorsel:
        image_paths.append(Path(args.gorsel))
    elif args.klasor:
        folder = Path(args.klasor)
        for p in sorted(folder.iterdir()):
            if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
                image_paths.append(p)
    else:
        raise ValueError("Tahmin için --gorsel veya --klasor parametresi verin.")

    for img_path in image_paths:
        with Image.open(img_path) as raw:
            image = ImageOps.exif_transpose(raw).convert("RGB")

        # Önce YOLOv11 ile aracı bulup eğitimdeki aynı akıllı kare kırpmayı uygula
        results = yolo.predict(
            source=image,
            classes=YOLO_VEHICLE_CLASSES,
            conf=0.35,
            device=str(device),
            verbose=False,
        )
        crop_note = "Tam Kare (YOLO araç bulamadı)"
        ready_img = image
        if results and results[0].boxes is not None and len(results[0].boxes) > 0:
            boxes = [tuple(map(float, b)) for b in results[0].boxes.xyxy.detach().cpu().numpy()]
            best_box = max(boxes, key=lambda b: max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1]))
            ready_img = context_aware_square_crop(image, best_box, target_size=img_size)
            crop_note = "YOLOv11 Kare Kırpma"

        tensor = eval_tf(ready_img).unsqueeze(0)
        probs = predict_batch_tta(model, tensor, device, amp_dtype)[0].cpu().numpy()
        top_indices = np.argsort(probs)[::-1][:3]

        print(f"\n[{img_path.name}] ({crop_note})")
        for rank, idx in enumerate(top_indices, start=1):
            print(f"  {rank}. {class_names[int(idx)]:30s} -> %{probs[int(idx)] * 100:5.2f}")


# =============================================================================
# ANA GİRİŞ NOKTASI
# =============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description="RTX 4070 İçin Araç Modeli Eğitim, Test ve Canlı Tahmin Aracı"
    )
    sub = parser.add_subparsers(dest="komut", required=True)

    p_train = sub.add_parser("egit", help="Veri seti üzerinde modeli eğit ve test et")
    p_train.add_argument("--veri", type=str, default="egitim_seti", help="Veri seti kök klasörü")
    p_train.add_argument("--cikti", type=str, default="egitim_cikti", help="Model ve grafik çıktı klasörü")
    p_train.add_argument("--model", type=str, default=DEFAULT_MODEL_NAME, help="timm model adı")
    p_train.add_argument("--boyut", type=int, default=DEFAULT_IMG_SIZE, help="Giriş görsel boyutu")
    p_train.add_argument("--batch", type=int, default=DEFAULT_BATCH_SIZE, help="Batch size (8 GB VRAM için 16 ideal)")
    p_train.add_argument("--epoch", type=int, default=DEFAULT_EPOCHS, help="Maksimum epoch sayısı")
    p_train.add_argument("--lr", type=float, default=DEFAULT_LR, help="Başlangıç öğrenme oranı")

    p_pred = sub.add_parser("tahmin", help="Eğitilmiş model ile fotoğraf tahmin et")
    p_pred.add_argument("--agirlik", type=str, default="egitim_cikti/en_iyi_model.pt", help="Model ağırlık dosyası")
    p_pred.add_argument("--gorsel", type=str, default=None, help="Tahmin edilecek tek görsel yolu")
    p_pred.add_argument("--klasor", type=str, default=None, help="Tahmin edilecek görsellerin klasörü")

    args = parser.parse_args()
    if args.komut == "egit":
        run_training(args)
    elif args.komut == "tahmin":
        run_prediction(args)


if __name__ == "__main__":
    main()