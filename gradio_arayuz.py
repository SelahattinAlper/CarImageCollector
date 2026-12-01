#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Araç Modeli Tanıma — Gradio Test Arayüzü
=========================================
Fotoğrafı sürükle-bırak yapın veya yapıştırın:
  - YOLOv11 ile aracı otomatik tespit edip 384x384 kare kırpar
  - Eğitilmiş ConvNeXt modeli + TTA ile Top-5 olasılıkları gösterir

Kurulum (Tek Satır):
    pip install gradio

Kullanım:
    python gradio_arayuz.py
    (Farklı ağırlık yolu için: python gradio_arayuz.py --agirlik egitim_cikti/en_iyi_model.pt)
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path
from typing import Dict, Tuple

# Windows 260 karakter dosya yolu sınırına (MAX_PATH) takılmamak için kısa geçici klasör
if os.name == "nt":
    os.environ.setdefault("GRADIO_TEMP_DIR", r"C:\gr_tmp")
    Path(os.environ["GRADIO_TEMP_DIR"]).mkdir(parents=True, exist_ok=True)

import gradio as gr
import numpy as np
import timm
import torch
from PIL import Image, ImageOps
from torchvision import transforms
from ultralytics import YOLO


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
YOLO_VEHICLE_CLASSES = [2, 5, 7]  # COCO: car, bus, truck


def format_class_name(slug: str) -> str:
    """'2024_hyundai_i20' -> '2024 Hyundai i20' formatına çevirir."""
    parts = slug.split("_")
    pretty = []
    for p in parts:
        if p.lower() in {"i20", "i30", "vw", "bmw"}:
            pretty.append(p.lower() if p.lower().startswith("i") else p.upper())
        else:
            pretty.append(p.capitalize())
    return " ".join(pretty)


def context_aware_square_crop(
    image: Image.Image,
    box_xyxy: Tuple[float, float, float, float],
    target_size: int = 384,
    padding_ratio: float = 0.10,
) -> Image.Image:
    """Aracın en/boy oranını bozmadan merkezli akıllı kare kırpma yapar."""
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


class CarPredictorService:
    """YOLOv11 kırpma + eğitilmiş ConvNeXt (TTA) tahmin servisi."""

    def __init__(self, weights_path: str) -> None:
        ckpt_path = Path(weights_path)
        if not ckpt_path.is_file():
            raise FileNotFoundError(
                f"Model ağırlığı bulunamadı: {ckpt_path}. "
                "Önce eğitimi tamamlayın veya --agirlik ile doğru yolu verin."
            )

        if torch.cuda.is_available():
            self.device = torch.device("cuda")
            self.amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        else:
            self.device = torch.device("cpu")
            self.amp_dtype = torch.float32

        print(f"[Gradio] Cihaz: {self.device} | Ağırlık yükleniyor: {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        self.model_name: str = ckpt["model_name"]
        self.img_size: int = int(ckpt["img_size"])
        self.class_names: list[str] = list(ckpt["class_names"])
        self.pretty_names: list[str] = [format_class_name(c) for c in self.class_names]

        self.model = timm.create_model(
            self.model_name, pretrained=False, num_classes=len(self.class_names)
        ).to(self.device)
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()

        self.yolo = YOLO("yolo11n.pt")
        self.eval_tf = transforms.Compose(
            [
                transforms.Resize(
                    (self.img_size, self.img_size),
                    interpolation=transforms.InterpolationMode.BICUBIC,
                ),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ]
        )
        print(f"[Gradio] Hazır! {len(self.class_names)} araç sınıfı yüklendi.")

    def predict(self, image: Image.Image | None) -> Tuple[Dict[str, float], Image.Image | None, str]:
        if image is None:
            return {}, None, "Lütfen bir araç fotoğrafı yükleyin."

        t0 = time.perf_counter()
        rgb = ImageOps.exif_transpose(image).convert("RGB")

        # 1. YOLOv11 ile aracı bul ve 384x384 akıllı kare kırp
        results = self.yolo.predict(
            source=rgb,
            classes=YOLO_VEHICLE_CLASSES,
            conf=0.30,
            device=str(self.device),
            verbose=False,
        )
        if results and results[0].boxes is not None and len(results[0].boxes) > 0:
            boxes = [tuple(map(float, b)) for b in results[0].boxes.xyxy.detach().cpu().numpy()]
            best_box = max(boxes, key=lambda b: max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1]))
            cropped = context_aware_square_crop(rgb, best_box, target_size=self.img_size)
            crop_status = "YOLOv11 aracı tespit edip kırptı"
        else:
            cropped = rgb.resize((self.img_size, self.img_size), Image.Resampling.LANCZOS)
            crop_status = "YOLO araç bulamadı — tam görsel kullanıldı"

        # 2. TTA (orijinal + yatay çevrilmiş) ile olasılık tahmini
        tensor = self.eval_tf(cropped).unsqueeze(0).to(self.device)
        flipped = torch.flip(tensor, dims=[3])
        use_amp = self.device.type == "cuda"

        with torch.no_grad(), torch.amp.autocast(
            device_type=self.device.type, dtype=self.amp_dtype, enabled=use_amp
        ):
            p_orig = torch.softmax(self.model(tensor), dim=1)
            p_flip = torch.softmax(self.model(flipped), dim=1)
            probs = (0.5 * (p_orig + p_flip))[0].float().cpu().numpy()

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        scores = {name: float(prob) for name, prob in zip(self.pretty_names, probs)}
        best_idx = int(np.argmax(probs))
        best_name = self.pretty_names[best_idx]
        best_pct = float(probs[best_idx]) * 100.0

        info = (
            f"**En Güçlü Tahmin:** {best_name} (**%{best_pct:.1f}**)  \n"
            f"**Kırpma:** {crop_status} | **Süre:** {elapsed_ms:.0f} ms"
        )
        return scores, cropped, info


def build_ui(service: CarPredictorService) -> gr.Blocks:
    with gr.Blocks(title="Araç Modeli Tanıma Sistemi") as demo:
        gr.Markdown(
            "# Araç Modeli Tanıma Test Arayüzü\n"
            "Bir araç fotoğrafı yükleyin, sürükleyip bırakın veya panodan (`Ctrl+V`) yapıştırın. "
            "Sistem önce **YOLOv11** ile aracı kırpar, ardından eğittiğiniz **ConvNeXt (TTA)** modeliyle tahmin eder."
        )

        with gr.Row():
            with gr.Column(scale=1):
                input_img = gr.Image(type="pil", label="Araç Fotoğrafı Yükle")
                run_btn = gr.Button("Tahmin Et", variant="primary")
            with gr.Column(scale=1):
                output_label = gr.Label(num_top_classes=5, label="Model Tahminleri (Top-5)")
                output_info = gr.Markdown()
                output_crop = gr.Image(type="pil", label="Modele Giren YOLOv11 Kırpıntısı (384×384)")

        run_btn.click(
            fn=service.predict,
            inputs=[input_img],
            outputs=[output_label, output_crop, output_info],
        )
        input_img.change(
            fn=service.predict,
            inputs=[input_img],
            outputs=[output_label, output_crop, output_info],
        )

    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description="Araç Modeli Tanıma Gradio Arayüzü")
    parser.add_argument(
        "--agirlik",
        type=str,
        default="egitim_cikti/en_iyi_model.pt",
        help="Eğitilmiş model ağırlık dosyası (varsayılan: egitim_cikti/en_iyi_model.pt)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=7860,
        help="Yerel web sunucu portu (varsayılan: 7860)",
    )
    parser.add_argument(
        "--paylas",
        action="store_true",
        help="Telefondan da test etmek için geçici herkese açık Gradio linki oluşturur",
    )
    args = parser.parse_args()

    service = CarPredictorService(args.agirlik)
    demo = build_ui(service)
    demo.launch(server_port=args.port, share=args.paylas, inbrowser=True)


if __name__ == "__main__":
    main()