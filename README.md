# Otonom Araç Görme ve Sürüş Destek Sistemi

## 📋 Proje Özeti

Bu proje, otonom araçlarda kullanılan temel **görüntü işleme ve derin öğrenme algoritmalarını** tek bir simülasyon sistemi içinde birleştiren bir **ADAS (Advanced Driver Assistance System)** simülasyonudur. Sistem, sürücüye karar destek ve uyarı sağlamak için tasarlanmıştır.

## 🏗️ Sistem Mimarisi

Sistem **3 ana modülden** oluşmaktadır:

### 1️⃣ Şerit Takibi ve Yol Analizi
- **Teknoloji:** OpenCV tabanlı klasik yöntemler (Canny Edge Detection, Hough Transform)
- **Özellikler:**
  - Perspective Transform (Bird's Eye View)
  - Şerit çizgisi tespiti
  - Araç konumunu şerit merkezine göre hesaplama
  - Şeritten sapma uyarısı

### 2️⃣ Trafik Levhası ve Trafik Işığı Tanıma
- **Teknoloji:** YOLOv8 (Deep Learning)
- **Özellikler:**
  - Trafik levhalarını gerçek zamanlı tanıma
  - Trafik ışığı durumu tespiti (Kırmızı/Sarı/Yeşil)
  - Bounding box ve confidence score ile görselleştirme

### 3️⃣ Nesne Tespiti ve Karar Mekanizması
- **Teknoloji:** YOLOv8
- **Özellikler:**
  - Araç, yaya ve bisiklet tespiti
  - Mesafe tahmini
  - Risk analizi ve uyarı üretimi
  - Tüm modüllerden gelen bilgileri birleştiren karar motoru

## 📦 Kurulum

### Gereksinimler
- Python 3.8+
- CUDA (opsiyonel, GPU hızlandırma için)

### Adımlar

1. **Repository'yi klonlayın veya indirin**

2. **Bağımlılıkları yükleyin:**
```bash
pip install -r requirements.txt
```

3. **YOLOv8 modeli otomatik olarak indirilecektir** (ilk çalıştırmada)

## 🚀 Kullanım

### YouTube Videosu ile Çalıştırma (Önerilen)

```bash
# Hızlı kullanım (ilk 10 dakika, 2x hız - varsayılan)
python run_youtube.py https://www.youtube.com/watch?v=7HaJArMDKgI

# Özel süre ve hız ile
python run_youtube.py https://www.youtube.com/watch?v=7HaJArMDKgI --duration 10 --speed 2.0

# Çıktıyı kaydetmek için
python run_youtube.py https://www.youtube.com/watch?v=7HaJArMDKgI --save

# Veya main.py ile doğrudan
python main.py --video https://www.youtube.com/watch?v=7HaJArMDKgI
```

**Özellikler:**
- **Varsayılan:** İlk 10 dakika, 2x hız
- **Süre ayarlama:** `--duration <dakika>` (örn: `--duration 5` = ilk 5 dakika)
- **Hız ayarlama:** `--speed <kat>` (örn: `--speed 1.5` = 1.5x hız)

**Not:** İlk kullanımda video otomatik olarak indirilir, işlenir (kırpılır ve hızlandırılır) ve `data/` klasörüne kaydedilir.

### Video Dosyası ile Çalıştırma

```bash
python main.py --video path/to/your/video.mp4
```

### Webcam ile Çalıştırma

```bash
python main.py --webcam
```

### Çıktıyı Kaydetme

```bash
python main.py --video path/to/your/video.mp4 --save
# veya
python run_youtube.py <youtube_url> --save
```

Çıktı dosyası `output/output_video.mp4` dizinine kaydedilir.

### Komut Satırı Parametreleri

- `--video`: Girdi video dosyası yolu veya YouTube URL
- `--youtube`: YouTube video URL (alternatif)
- `--webcam`: Webcam modunu etkinleştir
- `--output`: Çıktı dizini (varsayılan: `output/`)
- `--save`: İşlenmiş videoyu kaydet

## 📁 Proje Yapısı

```
Görüntü işleme Projesi/
├── main.py                      # Ana pipeline
├── config.py                    # Konfigürasyon dosyası
├── requirements.txt             # Bağımlılıklar
├── README.md                    # Bu dosya
├── modules/
│   ├── __init__.py
│   ├── lane_detection.py       # Modül 1: Şerit takibi
│   ├── traffic_sign_detection.py # Modül 2: Trafik levhası/ışığı
│   ├── object_detection.py     # Modül 3: Nesne tespiti
│   └── decision_engine.py      # Karar motoru
├── utils/
│   ├── __init__.py
│   └── visualization.py        # Görselleştirme yardımcıları
├── data/                        # Girdi videoları (oluşturun)
├── output/                      # Çıktı videoları (otomatik oluşturulur)
└── models/                      # Önceden eğitilmiş modeller (opsiyonel)
```

## 🎯 Özellikler

### Gerçek Zamanlı İşleme
- Frame-by-frame video işleme
- FPS gösterimi
- Performans optimizasyonu

### Görselleştirme (HUD)
- Head-Up Display benzeri arayüz
- Uyarı mesajları
- Şerit çizgileri overlay
- Bounding box'lar ve etiketler
- Bilgi paneli (mesafe, hız sınırı, vb.)

### Uyarı Sistemi
- Şeritten sapma uyarısı
- Trafik ışığı uyarıları (Kırmızı/Sarı)
- Yakın araç/yaya uyarıları
- Dur işareti uyarısı

## 🔧 Konfigürasyon

`config.py` dosyasında aşağıdaki parametreleri ayarlayabilirsiniz:

- **Lane Detection:** Canny thresholds, Hough Transform parametreleri
- **Object Detection:** Confidence threshold, IOU threshold
- **Decision Engine:** Güvenli mesafe oranı, uyarı eşikleri

## 📊 Önerilen Datasetler

### Şerit Takibi
- TuSimple Lane Detection Dataset
- CULane Dataset

### Trafik Levhası
- GTSRB (German Traffic Sign Recognition Benchmark)
- LISA Traffic Sign Dataset
- Bosch Small Traffic Lights Dataset

### Nesne Tespiti
- COCO Dataset (YOLOv8 varsayılan olarak kullanır)
- KITTI Object Detection Dataset

## 🧪 Test

Sistemi test etmek için:

1. Bir test videosu hazırlayın (dashcam veya dataset video)
2. Videonun yolunu `config.py` dosyasında belirtin veya komut satırından verin
3. Sistemi çalıştırın ve sonuçları gözlemleyin

## 📝 Notlar

- Bu sistem **eğitim ve simülasyon amaçlıdır**
- Gerçek araç kontrolü yapmaz, sadece görsel uyarı sağlar
- Trafik levhası tanıma için özel model eğitimi önerilir (daha iyi doğruluk için)
- Mesafe tahmini yaklaşık değerlerdir (gerçek sistemlerde stereo vision veya LiDAR kullanılır)
- **Video işleme (kırpma/hızlandırma) için ffmpeg gereklidir:**
  - macOS: `brew install ffmpeg`
  - Ubuntu/Debian: `sudo apt install ffmpeg`
  - Windows: [ffmpeg.org](https://ffmpeg.org/download.html) adresinden indirin

## 🔄 Geliştirilmesi Önerilen Özellikler

- [ ] Özel trafik levhası tanıma modeli eğitimi
- [ ] Stereo vision ile gerçek mesafe tahmini
- [ ] Hareket tahmini (optical flow)
- [ ] Çoklu şerit takibi
- [ ] Gece modu optimizasyonu
- [ ] Yol yüzeyi analizi

## 📄 Lisans

Bu proje akademik/öğrenim amaçlıdır.

## 👥 Yazar

Computer Vision + Autonomous Driving Systems Mühendisi

---

**Not:** İlk çalıştırmada YOLOv8 modeli otomatik olarak indirilecektir (~6MB). İnternet bağlantısı gereklidir.

