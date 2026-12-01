# 🚗 CarImageCollector

Araç modeli sınıflandırması için **uçtan uca eğitim veri seti hazırlayıcı**.
Bir araç listesi verirsin; araç internetten görselleri toplar, 5 aşamalı bir kalite hunisinden geçirir ve doğrudan eğitime hazır `train / val / test` klasörleri üretir.

Repoda ayrıca bu veri setiyle model eğitip test eden bir script (`predict.py`) ve tarayıcıdan sürükle-bırak ile tahmin yapan bir arayüz (`gradio_arayuz.py`) bulunur.

---

## ✨ Özellikler

**Görsel toplama**
- Google, Bing ve DuckDuckGo'dan **API anahtarı olmadan**, paralel arama

**5 aşamalı temizlik**
1. **Kimlik filtresi:** Marka + model + yıl (±2) eşleşmesi ve negatif kelime kontrolü
2. **Kalite kontrolü:** Çözünürlük, bulanıklık (Laplacian), pozlama ve YOLO11 ile araç tespiti
3. **CLIP saflık filtresi:** İç mekân, parça, render ve kaza fotoğraflarını eler
4. **Tekrar engelleme:** dHash + aHash ile aynı görselleri ayıklar
5. **Aykırı temizliği:** CLIP embedding merkez analiziyle yanlış modelleri otomatik ayırır

**Paketleme**
- Oranı bozmayan akıllı kare kırpma (varsayılan 384×384, LANCZOS)
- Stratified **%75 train / %15 val / %10 test** bölünmesi
- Ultralytics YOLO11-cls, PyTorch `ImageFolder` ve `timm` ile doğrudan uyumlu klasör yapısı

---

## 📦 Kurulum

Python 3.10 veya üstü önerilir.

```bash
git clone https://github.com/SelahattinAlper/CarImageCollector.git
cd CarImageCollector
python -m venv .venv
```

Sanal ortamı etkinleştir:

```bash
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate
```

**NVIDIA GPU kullanacaksan** önce PyTorch'un CUDA sürümünü kur:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
```

Ardından diğer paketleri kur:

```bash
pip install -r requirements.txt
```

> GPU yoksa doğrudan `pip install -r requirements.txt` yeterlidir; her şey CPU'da da çalışır, sadece daha yavaştır.
> YOLO11 ve CLIP ağırlıkları ilk çalıştırmada otomatik indirilir.

---

## 🚀 Kullanım

### 1. Veri setini topla

Her satırda bir araç olacak şekilde bir liste hazırla. Format için `ornek_arac_liste.txt` dosyasına bak:

```text
2024 Togg T10X
2020 Toyota Hilux
2024 Mitsubishi L200
```

> Boş satırlar ve `#` ile başlayan satırlar yok sayılır.

Çalıştır:

```bash
python image_collector.py --liste ornek_arac_liste.txt --adet 120
```

Liste dosyası yerine araçları doğrudan da verebilirsin:

```bash
python image_collector.py --araclar "2024 Togg T10X, 2020 Toyota Hilux" --adet 120
```

Hiç parametre vermezsen program araçları ve adedi sana sorar.

#### Parametreler

| Parametre | Varsayılan | Açıklama |
|---|---|---|
| `--liste` | – | Her satırda bir araç adı olan `.txt` dosyası |
| `--araclar` | – | Virgülle ayrılmış araç listesi |
| `--adet` | (sorulur) | Her araç için hedef temiz görsel sayısı (önerilen: 120–200) |
| `--boyut` | `384` | Kare görsel boyutu (piksel) |
| `--cikti` | `egitim_seti` | Çıktı klasörü |
| `--clip-model` | `openai/clip-vit-large-patch14` | CLIP modeli. Daha hızlı/hafif için: `openai/clip-vit-base-patch32` |
| `--ham-sakla` | kapalı | Kırpılmamış orijinal görselleri de yedekler |
| `--sadece-paketle` | kapalı | İndirme yapmadan mevcut havuzu yeniden train/val/test olarak böler |
| `--yil-min` / `--yil-max` | `2015` / `2026` | Yıl yazılmayan aramalar için yıl aralığı |
| `--marka-model-birlestir` | kapalı | Farklı yıllardaki aynı modeli tek sınıfta birleştirir (ör. `2023_hyundai_i20` + `2024_hyundai_i20` → `hyundai_i20`) |

#### Çıktı yapısı

```text
egitim_seti/
├── train/
│   ├── 2024_togg_t10x/
│   └── ...
├── val/
├── test/
├── _havuz_kirpilmis/     # Temizlenmiş tüm görsellerin havuzu
├── _elenen_aykirilar/    # Aykırı bulunup ayrılan görseller (kontrol için)
├── siniflar.json         # Sınıf listesi
└── ozet_rapor.json       # Sınıf başına görsel ve eleme sayıları
```

### 2. Model eğit ve test et (isteğe bağlı)

`predict.py`, ConvNeXt-Small (ImageNet-22k ön eğitimli) ile mixed precision eğitim yapar, test setinde TTA ile değerlendirir ve bir hata matrisi (`hata_matrisi.png`) çizer.

```bash
python predict.py egit --veri egitim_seti --cikti egitim_cikti
```

| Parametre | Varsayılan |
|---|---|
| `--model` | `convnext_small.fb_in22k_ft_in1k_384` |
| `--boyut` | `384` |
| `--batch` | `16` (8 GB VRAM için) |
| `--epoch` | `25` |
| `--lr` | `1.5e-4` |

Eğitilen modelle tahmin:

```bash
# Tek fotoğraf
python predict.py tahmin --gorsel araba.jpg

# Klasördeki tüm fotoğraflar
python predict.py tahmin --klasor test_fotolari
```

### 3. Web arayüzü (isteğe bağlı)

```bash
python gradio_arayuz.py
```

Tarayıcıda `http://localhost:7860` adresini aç, fotoğrafı sürükle-bırak yap. YOLO11 aracı otomatik bulup kırpar, model en olası 5 sonucu gösterir.

| Parametre | Varsayılan | Açıklama |
|---|---|---|
| `--agirlik` | `egitim_cikti/en_iyi_model.pt` | Model ağırlık dosyası |
| `--port` | `7860` | Yerel port |
| `--paylas` | kapalı | Telefondan test için geçici herkese açık link oluşturur |

---

## ⚠️ Not

Toplanan görseller internetten gelir ve telif hakları sahiplerine aittir. Bu araç kişisel, eğitim ve araştırma amaçlı veri seti hazırlamak için tasarlanmıştır; topladığın görselleri yeniden dağıtmadan önce kullanım koşullarını kontrol et.
