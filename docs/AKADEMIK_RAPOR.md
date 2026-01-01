# Otonom Araç Görme ve Sürüş Destek Sistemi
## Akademik Proje Raporu

---

## 1. Giriş

### 1.1 Proje Amacı

Bu proje, otonom araç teknolojilerinin temel bileşenlerini birleştiren bir **Advanced Driver Assistance System (ADAS)** simülasyonu geliştirmeyi amaçlamaktadır. Sistem, görüntü işleme ve derin öğrenme tekniklerini kullanarak:

- Yol şeritlerini tespit etme ve analiz etme
- Trafik levhalarını ve trafik ışıklarını tanıma
- Çevredeki nesneleri (araç, yaya, bisiklet) tespit etme
- Tüm bu bilgileri entegre ederek sürücüye uyarı ve destek sağlama

işlevlerini gerçek zamanlı olarak yerine getirmektedir.

### 1.2 Motivasyon

Otonom araç teknolojileri, ulaştırma sektöründe devrim yaratma potansiyeline sahiptir. Ancak tam otonomiye geçiş, güvenlik ve güvenilirlik açısından kademeli bir süreçtir. Bu nedenle, **sürücü destek sistemleri (ADAS)** otonom araçların öncüsü olarak kritik bir rol oynamaktadır.

Bu proje, akademik ve eğitim amaçlı olarak, ADAS sistemlerinin temel bileşenlerini anlaşılır ve modüler bir şekilde sunmaktadır.

### 1.3 Proje Kapsamı

**İçerilenler:**
- Gerçek zamanlı video işleme
- Üç ana modülün entegrasyonu
- Görsel uyarı sistemi (HUD)
- Modüler ve genişletilebilir kod yapısı

**İçerilmeyenler:**
- Gerçek araç kontrolü
- Donanım entegrasyonu
- Üretim seviyesi güvenlik testleri

---

## 2. Literatür Taraması

### 2.1 Şerit Takibi

**Klasik Yöntemler:**
- Canny Edge Detection (Canny, 1986)
- Hough Transform (Hough, 1962)
- Kalman Filtering (Kalman, 1960)

**Derin Öğrenme Yöntemleri:**
- LaneNet (Neven et al., 2018)
- SCNN (Pan et al., 2018)
- PolyLaneNet (Tabelini et al., 2020)

### 2.2 Nesne Tespiti

**Two-Stage Detectors:**
- R-CNN (Girshick et al., 2014)
- Faster R-CNN (Ren et al., 2015)

**One-Stage Detectors:**
- YOLO (Redmon et al., 2016)
- SSD (Liu et al., 2016)
- YOLOv8 (Ultralytics, 2023)

**Bu Projede:** YOLOv8 kullanılmıştır (hız ve doğruluk dengesi).

### 2.3 Trafik Levhası Tanıma

**Datasetler:**
- GTSRB (Stallkamp et al., 2012): 43 sınıf, 50,000+ görüntü
- LISA Dataset: ABD trafik levhaları
- TT100K: Çin trafik levhaları

**Yöntemler:**
- CNN tabanlı sınıflandırma
- Object detection (YOLO, SSD)
- Transfer Learning

---

## 3. Sistem Mimarisi

### 3.1 Genel Yapı

Sistem **modüler mimari** prensibine göre tasarlanmıştır:

```
┌─────────────────────────────────────────┐
│         Ana Pipeline (main.py)          │
└─────────────────────────────────────────┘
                    │
        ┌───────────┼───────────┐
        │           │           │
┌───────▼────┐ ┌───▼──────┐ ┌──▼─────────┐
│ Modül 1    │ │ Modül 2  │ │ Modül 3    │
│ Şerit      │ │ Trafik   │ │ Nesne      │
│ Takibi     │ │ Levhası  │ │ Tespiti    │
└───────┬────┘ └───┬──────┘ └──┬─────────┘
        │           │           │
        └───────────┼───────────┘
                    │
        ┌───────────▼───────────┐
        │   Decision Engine     │
        │   (Karar Motoru)      │
        └───────────┬───────────┘
                    │
        ┌───────────▼───────────┐
        │   Visualization       │
        │   (HUD)               │
        └───────────────────────┘
```

### 3.2 Modül Detayları

#### Modül 1: Şerit Takibi

**Girdi:** RGB frame (BGR formatında)

**İşlem Akışı:**
1. Grayscale dönüşümü
2. Perspective Transform (Bird's Eye View)
3. Gaussian Blur
4. Canny Edge Detection
5. ROI (Region of Interest) maskesi
6. Probabilistic Hough Transform
7. Şerit çizgisi filtreleme (slope-based)
8. Ortalama şerit çizgisi hesaplama
9. Offset hesaplama

**Çıktı:**
- Şerit çizgileri koordinatları
- Araç offset değeri (piksel)
- Şerit sapması durumu (boolean)

**Zaman Karmaşıklığı:** O(n) - n: piksel sayısı

#### Modül 2: Trafik Levhası ve Işık Tanıma

**Girdi:** RGB frame

**İşlem Akışı:**
1. YOLOv8 inference
2. NMS (Non-Maximum Suppression)
3. Sınıf filtreleme
4. Trafik ışığı durumu tespiti (HSV color space)
5. ROI extraction ve analiz

**Çıktı:**
- Tespit edilen levhalar/ışıklar listesi
- Bounding box koordinatları
- Confidence scores
- Trafik ışığı durumu (red/yellow/green)

**Model:** YOLOv8n (6.2M parametre, ~6MB)

#### Modül 3: Nesne Tespiti

**Girdi:** RGB frame

**İşlem Akışı:**
1. YOLOv8 inference
2. NMS
3. Mesafe tahmini (bounding box tabanlı)
4. Risk analizi
5. Uyarı üretimi

**Çıktı:**
- Tespit edilen nesneler (araç, yaya, bisiklet)
- Bounding box'lar ve sınıflar
- Tahmini mesafeler (metre)
- Uyarı mesajları

**Mesafe Tahmini Metodu:**
Basitleştirilmiş pinhole camera model:
```
distance ≈ f(bbox_height, frame_height, object_type)
```

#### Modül 4: Karar Motoru

**Girdi:** Tüm modüllerden gelen bilgiler

**Kurallar:**
1. **Şerit Sapması:**
   - IF |offset| > threshold THEN "Şeride Dön"

2. **Trafik Işığı:**
   - IF state == "red" THEN "Kırmızı Işık - Dur"
   - IF state == "yellow" THEN "Sarı Işık - Hazır Ol"

3. **Yakın Nesne:**
   - IF vehicle_distance < 10m THEN "Hız Düşür"
   - IF pedestrian_distance < 15m THEN "Yaya Tespit Edildi"

4. **Stop İşareti:**
   - IF stop_sign_detected THEN "Dur İşareti"

**Uyarı Önceliklendirme:**
- Yüksek: Trafik ışığı, Stop işareti
- Orta: Yakın nesne
- Düşük: Şerit sapması

**Cooldown Mekanizması:**
Aynı uyarının çok sık tekrarlanmasını önlemek için frame-based cooldown.

---

## 4. Uygulama Detayları

### 4.1 Teknoloji Stack

- **Python 3.8+**: Ana programlama dili
- **OpenCV 4.8+**: Görüntü işleme
- **PyTorch 2.0+**: Derin öğrenme framework
- **Ultralytics YOLOv8**: Nesne tespiti
- **NumPy**: Numerik işlemler
- **Matplotlib**: Görselleştirme (rapor için)

### 4.2 Veri Seti Seçimi

**Şerit Takibi:**
- TuSimple veya CULane datasetleri önerilir
- Bu projede genel video dosyaları ile test edilebilir

**Trafik Levhası:**
- **Mevcut:** COCO dataset (sınırlı trafik levhası sınıfları)
- **Önerilen:** GTSRB veya LISA ile özel model eğitimi

**Nesne Tespiti:**
- **COCO Dataset:** YOLOv8 varsayılan olarak COCO üzerinde eğitilmiştir
- 80 sınıf içerir (person, car, bicycle, vb.)

### 4.3 Performans Optimizasyonu

**Hızlandırma Yöntemleri:**
1. GPU kullanımı (CUDA)
2. Model optimizasyonu (quantization, pruning)
3. Frame skipping (opsiyonel)
4. ROI-based processing

**Tahmini Performans:**
- CPU: ~10-15 FPS
- GPU: ~30-60 FPS

---

## 5. Deneyler ve Sonuçlar

### 5.1 Test Senaryoları

1. **Şerit Takibi Testi:**
   - Düz yolda şerit takibi
   - Virajlı yolda şerit takibi
   - Kötü aydınlatma koşulları

2. **Nesne Tespiti Testi:**
   - Araç tespiti (farklı açılardan)
   - Yaya tespiti
   - Çoklu nesne senaryoları

3. **Entegrasyon Testi:**
   - Tüm modüllerin birlikte çalışması
   - Uyarı sisteminin doğruluğu

### 5.2 Metrikler

**Şerit Takibi:**
- Doğruluk: Görüntü kalitesine ve yol koşullarına bağlı
- Robustluk: Edge detection parametrelerine hassas

**Nesne Tespiti:**
- mAP50 (YOLOv8n): ~37% (COCO validation set)
- Inference Time: ~10ms (GPU), ~50ms (CPU)

**Trafik Levhası:**
- Mevcut: COCO classes ile sınırlı doğruluk
- Özel model ile: %95+ (GTSRB)

### 5.3 Zorluklar ve Sınırlamalar

**Zorluklar:**
1. Farklı aydınlatma koşulları
2. Kötü hava koşulları (yağmur, kar)
3. Gölgeler ve yansımalar
4. Hızlı hareket ve motion blur

**Sınırlamalar:**
1. Mesafe tahmini yaklaşık değerler (stereo vision yok)
2. Trafik levhası tanıma için özel model gerekli
3. Gerçek zamanlı performans donanıma bağlı
4. Sadece görsel uyarı (araç kontrolü yok)

---

## 6. Sonuç ve Gelecek Çalışmalar

### 6.1 Sonuç

Bu proje, ADAS sistemlerinin temel bileşenlerini başarıyla entegre etmiştir. Sistem, modüler yapısı sayesinde kolayca genişletilebilir ve iyileştirilebilir. Her modül bağımsız olarak test edilebilir ve farklı algoritmalarla değiştirilebilir.

### 6.2 Gelecek Geliştirmeler

**Kısa Vadeli:**
1. Özel trafik levhası modeli eğitimi (GTSRB)
2. Daha iyi mesafe tahmini algoritmaları
3. Gece modu optimizasyonu

**Orta Vadeli:**
1. Stereo vision entegrasyonu
2. Optical flow ile hareket tahmini
3. Çoklu kamera desteği

**Uzun Vadeli:**
1. Sensor fusion (kamera + LiDAR + radar)
2. Reinforcement learning ile karar motoru
3. End-to-end deep learning pipeline
4. Gerçek zamanlı araç kontrolü entegrasyonu

### 6.3 Akademik Katkı

Bu proje, öğrencilerin ve araştırmacıların:
- Computer vision algoritmalarını öğrenmelerine
- ADAS sistemlerini anlamalarına
- Modüler yazılım tasarımı prensiplerini uygulamalarına

katkı sağlamaktadır.

---

## 7. Referanslar

1. Canny, J. (1986). A computational approach to edge detection. *IEEE Transactions on pattern analysis and machine intelligence*, (6), 679-698.

2. Hough, P. V. (1962). Method and means for recognizing complex patterns. *U.S. Patent 3,069,654*.

3. Redmon, J., Divvala, S., Girshick, R., & Farhadi, A. (2016). You only look once: Unified, real-time object detection. *Proceedings of the IEEE conference on computer vision and pattern recognition*, 779-788.

4. Bochkovskiy, A., Wang, C. Y., & Liao, H. Y. M. (2020). Yolov4: Optimal speed and accuracy of object detection. *arXiv preprint arXiv:2004.10934*.

5. Stallkamp, J., Schlipsing, M., Salmen, J., & Igel, C. (2012). Man vs. computer: Benchmarking machine learning algorithms for traffic sign recognition. *Neural networks*, 32, 323-332.

6. Neven, D., De Brabandere, B., Georgoulis, S., Proesmans, M., & Van Gool, L. (2018). Towards end-to-end lane detection: an instance segmentation approach. *2018 IEEE intelligent vehicles symposium (IV)*, 286-291.

7. Pan, X., Shi, J., Luo, P., Wang, X., & Tang, X. (2018). Spatial as deep: Spatial CNN for traffic scene understanding. *Proceedings of the AAAI Conference on Artificial Intelligence*, 32(1).

---

## Ekler

### Ek A: Kod Yapısı

Detaylı kod yapısı için `README.md` dosyasına bakınız.

### Ek B: Konfigürasyon Parametreleri

Tüm parametreler `config.py` dosyasında tanımlanmıştır.

### Ek C: Teorik Altyapı

Detaylı algoritma açıklamaları için `docs/TEORI.md` dosyasına bakınız.

---

**Hazırlayan:** Computer Vision + Autonomous Driving Systems Mühendisi  
**Tarih:** 2024  
**Versiyon:** 1.0

