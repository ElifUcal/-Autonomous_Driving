# Kurulum Rehberi

## Sistem Gereksinimleri

### Minimum Gereksinimler
- **İşletim Sistemi:** Windows 10/11, macOS 10.14+, veya Linux (Ubuntu 18.04+)
- **Python:** 3.8 veya üzeri
- **RAM:** 4 GB (8 GB önerilir)
- **Disk Alanı:** ~2 GB (modeller dahil)

### Önerilen Gereksinimler
- **GPU:** NVIDIA GPU (CUDA desteği için)
- **RAM:** 8 GB veya üzeri
- **CPU:** 4+ çekirdek

---

## Adım Adım Kurulum

### 1. Python Kurulumu

#### Windows
1. [Python.org](https://www.python.org/downloads/) adresinden Python 3.8+ indirin
2. Kurulum sırasında "Add Python to PATH" seçeneğini işaretleyin
3. Kurulumu tamamlayın

#### macOS
```bash
# Homebrew ile
brew install python@3.9

# veya python.org'dan indirin
```

#### Linux (Ubuntu/Debian)
```bash
sudo apt update
sudo apt install python3.8 python3-pip
```

### 2. Proje Klasörüne Geçiş

```bash
cd "/Users/elifnazucal/Desktop/Görüntü işleme Projesi"
```

### 3. Virtual Environment Oluşturma (Önerilir)

#### Windows
```bash
python -m venv venv
venv\Scripts\activate
```

#### macOS/Linux
```bash
python3 -m venv venv
source venv/bin/activate
```

### 4. Bağımlılıkları Yükleme

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

**Not:** İlk çalıştırmada YOLOv8 modeli otomatik olarak indirilecektir (~6MB).

### 5. FFmpeg Kurulumu (Video İşleme İçin)

YouTube videolarını kırpma ve hızlandırma özellikleri için ffmpeg gereklidir:

#### macOS
```bash
brew install ffmpeg
```

#### Linux (Ubuntu/Debian)
```bash
sudo apt update
sudo apt install ffmpeg
```

#### Windows
[ffmpeg.org](https://ffmpeg.org/download.html) adresinden indirip PATH'e ekleyin.

Kurulumu doğrulamak için:
```bash
ffmpeg -version
```

### 6. GPU Desteği (Opsiyonel - CUDA)

GPU hızlandırma için PyTorch CUDA versiyonunu yükleyin:

#### CUDA 11.8 (Örnek)
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

#### CUDA 12.1 (Örnek)
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

CUDA versiyonunuzu kontrol etmek için:
```bash
nvidia-smi
```

### 7. Gerekli Klasörleri Oluşturma

```bash
mkdir -p data
mkdir -p output
mkdir -p models
```

---

## Kurulumu Doğrulama

### Test 1: Bağımlılıkları Kontrol

```bash
python -c "import cv2; import torch; import numpy; print('All dependencies OK')"
```

### Test 2: Modül İçe Aktarma

```bash
python -c "from modules.lane_detection import LaneDetector; print('Modules OK')"
```

### Test 3: YOLOv8 Model İndirme

```bash
python -c "from ultralytics import YOLO; model = YOLO('yolov8n.pt'); print('YOLOv8 OK')"
```

---

## İlk Çalıştırma

### 1. Test Video Hazırlama

Bir test videosu hazırlayın ve `data/` klasörüne yerleştirin:
```bash
# Örnek
cp your_test_video.mp4 data/test_video.mp4
```

### 2. Sistemi Çalıştırma

```bash
# Video ile
python main.py --video data/test_video.mp4

# Webcam ile
python main.py --webcam

# Çıktıyı kaydet
python main.py --video data/test_video.mp4 --save
```

### 3. Tek Frame Test

```bash
python test_single_frame.py --image path/to/test_image.jpg
```

---

## Sorun Giderme

### Hata: "No module named 'cv2'"

**Çözüm:**
```bash
pip install opencv-python
```

### Hata: "CUDA out of memory"

**Çözüm:**
- Daha küçük bir model kullanın (config.py'de `yolov8n.pt` zaten kullanılıyor)
- Video çözünürlüğünü düşürün
- Batch size'ı azaltın

### Hata: "YOLOv8 model download failed"

**Çözüm:**
- İnternet bağlantınızı kontrol edin
- Manuel olarak modeli indirin:
  ```bash
  wget https://github.com/ultralytics/assets/releases/download/v0.0.0/yolov8n.pt -O yolov8n.pt
  ```

### Hata: "Permission denied" (Linux/macOS)

**Çözüm:**
```bash
chmod +x main.py
```

### Webcam Açılmıyor

**Çözüm:**
- Farklı kamera ID'leri deneyin (0, 1, 2, ...)
- `main.py` içinde `process_webcam(camera_id=1)` şeklinde değiştirin

---

## Performans Optimizasyonu

### CPU Kullanımı
- Varsayılan ayarlar CPU için optimize edilmiştir
- Beklenen FPS: ~10-15

### GPU Kullanımı
- CUDA yüklüyse otomatik kullanılır
- Beklenen FPS: ~30-60

### Model Seçenekleri
`config.py` dosyasında model boyutunu değiştirebilirsiniz:
- `yolov8n.pt` - Nano (en hızlı, ~6MB)
- `yolov8s.pt` - Small (orta, ~22MB)
- `yolov8m.pt` - Medium (yavaş, ~52MB)
- `yolov8l.pt` - Large (çok yavaş, ~87MB)
- `yolov8x.pt` - XLarge (en yavaş, ~136MB)

---

## Önerilen Geliştirme Ortamı

### IDE
- **VS Code** (Python extension ile)
- **PyCharm**
- **Jupyter Notebook** (analiz için)

### Yararlı VS Code Extensions
- Python
- Pylance
- Python Docstring Generator

---

## Ek Kaynaklar

### Dataset İndirme
- **KITTI:** http://www.cvlibs.net/datasets/kitti/
- **TuSimple:** https://github.com/TuSimple/tusimple-benchmark
- **GTSRB:** https://www.kaggle.com/datasets/meowmeowmeowmeowmeow/gtsrb-german-traffic-sign

### Dokümantasyon
- OpenCV: https://docs.opencv.org/
- YOLOv8: https://docs.ultralytics.com/
- PyTorch: https://pytorch.org/docs/

---

## Destek

Sorun yaşarsanız:
1. Bu rehberi tekrar okuyun
2. Hata mesajını kontrol edin
3. GitHub Issues (eğer proje GitHub'da ise) bölümüne bakın

---

**Kurulum tamamlandı!** Artık sistemi kullanmaya başlayabilirsiniz. 🚀

