# Teorik Altyapı ve Algoritma Açıklamaları

## 📚 İçindekiler

1. [Şerit Takibi Algoritmaları](#1-şerit-takibi-algoritmaları)
2. [Trafik Levhası ve Işık Tanıma](#2-trafik-levhası-ve-ışık-tanıma)
3. [Nesne Tespiti](#3-nesne-tespiti)
4. [Karar Motoru](#4-karar-motoru)

---

## 1. Şerit Takibi Algoritmaları

### 1.1 Perspective Transform (Kuş Bakışı Görünüm)

**Amaç:** Görüntüyü kuş bakışı perspektifine dönüştürerek şerit çizgilerinin daha kolay tespit edilmesini sağlamak.

**Matematiksel Temel:**

Perspektif dönüşümü homojen koordinatlar kullanılarak yapılır:

```
[x']   [a b c]   [x]
[y'] = [d e f] × [y]
[w']   [g h i]   [1]
```

Dönüşüm matrisi `M` 8 parametreli bir homography matrisidir ve 4 nokta çifti (source → destination) ile hesaplanır.

**Uygulama:**
- Source noktaları: Kameranın görüş açısındaki trapez şeklindeki bölge
- Destination noktaları: Dikdörtgen şeklindeki kuş bakışı görünüm

### 1.2 Canny Edge Detection

**Algoritma Adımları:**

1. **Gaussian Blur:** Gürültüyü azaltmak için Gaussian filtresi uygulanır
   ```
   G(x,y) = (1/(2πσ²)) × e^(-(x²+y²)/(2σ²))
   ```

2. **Gradient Hesaplama:**
   - Sobel operatörü ile gradyan hesaplanır
   - Magnitude: `|G| = √(Gx² + Gy²)`
   - Direction: `θ = arctan(Gy/Gx)`

3. **Non-Maximum Suppression:**
   - Kenar kalınlığını azaltmak için gradyan yönünde maksimum olmayan pikseller sıfırlanır

4. **Double Threshold:**
   - Yüksek eşik değeri: Güçlü kenarlar
   - Düşük eşik değeri: Zayıf kenarlar
   - Zayıf kenarlar sadece güçlü kenarlara bağlıysa korunur

### 1.3 Hough Transform

**Amaç:** Edge detection sonucunda elde edilen piksel koordinatlarını parametrik uzayda çizgilere dönüştürmek.

**Parametrik Denklem:**
```
ρ = x·cos(θ) + y·sin(θ)
```

- `ρ`: Orijinden çizgiye olan mesafe
- `θ`: Çizginin normal açısı

**Algoritma:**
1. Her edge pikseli için tüm olası (ρ, θ) değerleri hesaplanır
2. Bir accumulator array'de oylama yapılır
3. Yeterli oy alan (ρ, θ) çiftleri çizgi olarak kabul edilir

**Probabilistic Hough Transform:**
- Rastgele piksel seçimi ile daha hızlı çalışır
- Minimum çizgi uzunluğu ve maksimum boşluk parametreleri ile filtreleme

### 1.4 Şerit Filtreleme ve Ortalama

**Slope-Based Filtering:**
- Sol şerit: Negatif slope (eğim)
- Sağ şerit: Pozitif slope

**Ortalama Hesaplama:**
- Birden fazla tespit edilen çizgi için slope ve intercept değerleri ortalaması alınır
- Daha stabil şerit çizgisi elde edilir

**Offset Hesaplama:**
- Sol ve sağ şeritlerin kesişim noktası bulunur
- Frame merkezi ile şerit merkezi arasındaki fark offset olarak hesaplanır

---

## 2. Trafik Levhası ve Işık Tanıma

### 2.1 YOLOv8 Mimarisi

**YOLO (You Only Look Once)** nesne tespiti için tek-stage bir algoritmadır.

**YOLOv8 Özellikleri:**
- **Backbone:** CSPDarknet tabanlı
- **Neck:** PANet (Path Aggregation Network)
- **Head:** Decoupled head (classification ve localization ayrı)

**Çalışma Prensibi:**
1. Görüntü grid'e bölünür (örn: 640×640 → 80×80, 40×40, 20×20 gridler)
2. Her grid hücresi için bounding box koordinatları, confidence score ve class probability tahmin edilir
3. Non-Maximum Suppression (NMS) ile en iyi tahminler seçilir

**Loss Function:**
- Classification Loss: Cross-Entropy
- Localization Loss: Complete IoU (CIoU)
- Objectness Loss: Binary Cross-Entropy

### 2.2 Trafik Işığı Durumu Tespiti

**Renk Tabanlı Tespit:**

HSV (Hue, Saturation, Value) renk uzayında filtreleme:

- **Kırmızı:**
  - HSV aralıkları: [0-10] ve [170-180] (kırmızı HSV'de wrap-around yapar)

- **Sarı:**
  - HSV aralığı: [20-30]

- **Yeşil:**
  - HSV aralığı: [40-80]

**Algoritma:**
1. Trafik ışığı bounding box'ı ROI olarak çıkarılır
2. HSV'ye dönüştürülür
3. Her renk için mask oluşturulur
4. Dominant renk tespit edilir (piksel sayısına göre)

**Geliştirilmesi Önerilen:**
- Convolutional Neural Network ile daha doğru durum tespiti
- Temporal bilgi kullanımı (video sequence)

### 2.3 Özel Model Eğitimi

**GTSRB Dataset ile Eğitim:**
- 43 sınıf trafik levhası
- ~50,000 görüntü
- Fine-tuning YOLOv8 pre-trained modeli

**Transfer Learning:**
```
YOLOv8 (COCO pre-trained) → GTSRB fine-tuning
```

---

## 3. Nesne Tespiti

### 3.1 YOLOv8 ile Nesne Tespiti

**Tespit Edilen Sınıflar:**
- Person (0)
- Bicycle (1)
- Car (2)
- Motorcycle (3)
- Bus (5)
- Truck (7)

### 3.2 Mesafe Tahmini

**Pinhole Camera Model:**

```
d = (f × H_real) / (h_pixel × sensor_height)
```

- `d`: Mesafe (metre)
- `f`: Fokal uzunluk (piksel)
- `H_real`: Gerçek dünya yüksekliği (metre)
- `h_pixel`: Piksel cinsinden yükseklik
- `sensor_height`: Sensör yüksekliği

**Basitleştirilmiş Yaklaşım:**

Gerçek sistemlerde stereo vision veya LiDAR kullanılır. Bu projede bounding box yüksekliğine dayalı yaklaşık tahmin:

```
distance_ratio = bbox_height / frame_height
```

Empirik formül ile mesafe hesaplanır:
- Yakın mesafe: distance_ratio > 0.3
- Orta mesafe: 0.1 < distance_ratio < 0.3
- Uzak mesafe: distance_ratio < 0.1

**Gerçek Dünya Yükseklikleri:**
- Person: ~1.7 m
- Car: ~1.5 m
- Bus: ~3.0 m
- Truck: ~2.5 m

### 3.3 Risk Analizi

**Güvenli Mesafe Kuralları:**
- Araç: < 10m → "Çok Yakın", 10-20m → "Yakın"
- Yaya: < 15m → "Dikkat"

**Hız Faktörü:**
- Gerçek sistemlerde hız bilgisi ile dinamik mesafe hesaplanır
- Bu projede statik eşikler kullanılmıştır

---

## 4. Karar Motoru

### 4.1 Rule-Based Decision Engine

**Kural Tabanlı Sistem:**

```
IF (lane_departure) AND (offset > threshold) THEN
    WARNING: "Şeride Dön"

IF (traffic_light == "red") THEN
    WARNING: "Kırmızı Işık - Dur"

IF (closest_vehicle.distance < 10m) THEN
    WARNING: "Hız Düşür"
```

### 4.2 Uyarı Önceliklendirme

**Öncelik Seviyeleri:**
1. **Yüksek:** Trafik ışığı (kırmızı), Stop işareti
2. **Orta:** Yakın nesne (araç/yaya)
3. **Düşük:** Şerit sapması, Bilgi mesajları

### 4.3 Cooldown Mekanizması

Aynı uyarının çok sık tekrarlanmasını önlemek için:
- Her uyarı tipi için frame sayacı tutulur
- Belirli frame sayısı geçmeden aynı uyarı tekrar gösterilmez

### 4.4 Gelecek Geliştirmeler

**Bayesian Network:**
- Olasılıksal karar verme
- Belirsizlik yönetimi

**Reinforcement Learning:**
- Senaryo tabanlı öğrenme
- Optimal uyarı zamanlaması

**Multi-Modal Fusion:**
- Kamera + LiDAR + Radar verisi birleştirme
- Sensor fusion ile daha güvenilir kararlar

---

## 📊 Performans Metrikleri

### Şerit Takibi
- **Doğruluk:** Edge detection kalitesine bağlı
- **FPS:** ~30 FPS (CPU), ~60+ FPS (GPU)

### Nesne Tespiti
- **mAP (mean Average Precision):**
  - YOLOv8n (COCO): mAP50 ~37%
  - YOLOv8s: mAP50 ~44%
- **Inference Time:**
  - YOLOv8n: ~10ms (GPU), ~50ms (CPU)

### Trafik Levhası Tanıma
- **Doğruluk:** Özel model ile %95+ (GTSRB)
- **Mevcut:** COCO classes ile sınırlı

---

## 🔬 Matematiksel Formüller Özeti

### Perspective Transform
```
[x'] = M × [x]
[y']     [y]
[1 ]     [1]
```

### Canny Edge
```
G = √(Gx² + Gy²)
```

### Hough Transform
```
ρ = x·cos(θ) + y·sin(θ)
```

### Mesafe Tahmini
```
d = (f × H_real) / h_pixel
```

### IoU (Intersection over Union)
```
IoU = (Area of Overlap) / (Area of Union)
```

---

**Referanslar ve İleri Okuma:**
1. Canny, J. (1986). "A Computational Approach to Edge Detection"
2. Redmon et al. (2016). "You Only Look Once: Unified, Real-Time Object Detection"
3. Bochkovskiy et al. (2020). "YOLOv4: Optimal Speed and Accuracy of Object Detection"
4. Hough, P. (1962). "Method and means for recognizing complex patterns"

