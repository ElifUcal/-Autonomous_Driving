# Lane Detector - Hough Transform Legacy Method

## Genel Bakış

Bu modül, klasik bilgisayar görüşü teknikleri kullanarak şerit tespiti yapar. Sliding window ve bird's-eye view yerine **Canny + HoughLinesP + slope-based separation** yaklaşımını kullanır.

## Pipeline Adımları

### 1. Kenar Tespit (Edge Detection)
- **GaussianBlur**: Gürültü azaltma (5x5 kernel)
- **Grayscale**: BGR → Gray dönüşümü
- **Canny**: Kenar tespiti (low=50, high=150)

### 2. İlgili Bölge (ROI - Region of Interest)
- **Polygon Mask**: Sadece yol bölgesini işle
- **Normalize Koordinatlar**: Çözünürlükten bağımsız (ratio-based)
- Varsayılan ROI:
  ```
  [0.1, 1.0]   # Sol alt
  [0.45, 0.6]  # Sol üst
  [0.55, 0.6]  # Sağ üst
  [0.9, 1.0]   # Sağ alt
  ```

### 3. Hough Transform
- **HoughLinesP**: Doğru segmentlerini bul
- Parametreler:
  - `rho=1`: Mesafe çözünürlüğü (piksel)
  - `theta=π/180`: Açı çözünürlüğü (1 derece)
  - `threshold=50`: Minimum oy sayısı
  - `minLineLength=50`: Minimum çizgi uzunluğu
  - `maxLineGap=150`: Maximum boşluk

### 4. Sol/Sağ Şerit Ayrımı
- **Slope Calculation**: `slope = (y2-y1)/(x2-x1)`
- **Left Lane**: `slope < 0` (sola giden)
- **Right Lane**: `slope > 0` (sağa giden)
- **Filtering**:
  - Min slope: 0.3 (çok yatık çizgileri at)
  - Max slope: 3.0 (çok dik çizgileri at)

### 5. Gürültü Ayıklama (Noise Filtering)
- **Z-Score Method**: İstatistiksel outlier detection
- Threshold: 2.0 (2 standart sapma)
- Hem slope hem intercept için uygula

### 6. Ortalama Eğim/Kesişim
- Her şerit için tüm çizgilerin ortalamasını al
- `avg_slope = mean(slopes)`
- `avg_intercept = mean(intercepts)`

### 7. Şerit Koordinatları
- **y = mx + c** formülünden **x = (y-c)/m**
- `y1 = frame_height` (alt)
- `y2 = frame_height * 0.6` (üst)
- Sol ve sağ için (x1, y1), (x2, y2) hesapla

### 8. Merkez ve Yön
- **Lane Center**: `(left_x + right_x) / 2`
- **Offset**: `lane_center - vehicle_center`
- **Heading**: `arctan2(dx, dy)` → derece

## Confidence Hesaplaması

```python
if left_lane AND right_lane:
    confidence = 0.9  # Yüksek
elif left_lane OR right_lane:
    confidence = 0.6  # Orta
else:
    confidence = 0.2  # Düşük (hold mode)
```

## Temporal Smoothing

- **Hold Mechanism**: Şerit kaybında 10 frame boyunca önceki değerleri kullan
- **Fallback**: Tek şerit durumunda varsayılan genişlik ekle

## Konfigürasyon

### balanced.yaml Örneği

```yaml
lane:
  mode: hough_legacy  # VEYA v2_sliding_window
  
  hough:
    # ROI Polygon (normalize ratios)
    roi_polygon:
      - [0.1, 1.0]    # Bottom-left
      - [0.45, 0.6]   # Top-left
      - [0.55, 0.6]   # Top-right
      - [0.9, 1.0]    # Bottom-right
    
    # Canny Edge Detection
    canny_low: 50
    canny_high: 150
    
    # Hough Transform
    hough_rho: 1
    hough_threshold: 50
    hough_min_line_len: 50
    hough_max_line_gap: 150
    
    # Slope Filtering
    min_slope: 0.3
    max_slope: 3.0
    
    # Noise Filtering
    z_score_threshold: 2.0
    
    # Single Lane Fallback
    single_lane_offset_ratio: 0.15
    
    # Visualization
    left_color: [0, 0, 255]    # Red (BGR)
    right_color: [255, 0, 0]   # Blue (BGR)
    center_color: [0, 255, 0]  # Green (BGR)
    line_thickness: 8
    show_center: true
  
  meters:
    xm_per_pix: 0.005285  # ~3.7m / 700px
```

## Kullanım

### Python API

```python
from src.detectors.lane_detector_hough import LaneDetectorHough
from src.config.load_config import load_preset

config = load_preset("balanced")
detector = LaneDetectorHough(config["lane"]["hough"])

frame, lane_info = detector.process(frame)

print(f"Detected: {lane_info.detected}")
print(f"Confidence: {lane_info.confidence:.2f}")
print(f"Offset: {lane_info.offset_px:.1f} px ({lane_info.offset_m:+.2f} m)")
print(f"Heading: {lane_info.heading_deg:+.1f} deg")
```

### Command Line

```bash
# Varsayılan (balanced config, hough_legacy mode)
python run_youtube.py "https://www.youtube.com/watch?v=oTEn8jeKKv8"

# Belirli bir config ile
python run_youtube.py "URL" --config balanced

# V2 sliding window moduna geçmek için
# config/presets/balanced.yaml içinde mode: v2_sliding_window
```

## Avantajlar

✅ **Hızlı**: CPU'da çok hızlı çalışır (GPU gereksiz)  
✅ **Basit**: Klasik CV, anlaşılır pipeline  
✅ **Güvenilir**: Çoğu videoda stabil sonuçlar  
✅ **Çözünürlük Bağımsız**: Normalize ROI koordinatları  

## Dezavantajlar

❌ **Eğri Yollar**: Kavisli yollarda polinom fit kadar iyi değil  
❌ **Aşırı Gölge**: Çok karanlık videolarda zayıf (CLAHE yok)  
❌ **Kırık Çizgiler**: Kesik çizgilerde sliding window daha robust  

## Karşılaştırma

| Özellik | Hough Legacy | V2 Sliding Window |
|---------|--------------|-------------------|
| Hız | ⭐⭐⭐⭐⭐ | ⭐⭐⭐ |
| Eğri Yollar | ⭐⭐ | ⭐⭐⭐⭐⭐ |
| Gölge/Gece | ⭐⭐⭐ | ⭐⭐⭐⭐⭐ (CLAHE) |
| Basitlik | ⭐⭐⭐⭐⭐ | ⭐⭐ |
| Düz Yollar | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐ |

## Notlar

- **Varsayılan Mode**: `hough_legacy` (senin için daha iyi çalışıyor)
- **ROI Kalibrasyon**: Video perspektifine göre `roi_polygon` noktalarını ayarla
- **Confidence Threshold**: HUD'da `Lane Conf: 0.90` gösterilir
- **Hold Mechanism**: 10 frame şerit kaybında önceki değerleri tutar

