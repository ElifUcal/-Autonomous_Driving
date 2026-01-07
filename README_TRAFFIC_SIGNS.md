# Trafik İşareti Tespiti - Özel Model Kullanımı

## Sorun
COCO dataset'i sadece **2 trafik işareti class'ı** içerir:
- ✅ Stop sign (11)
- ✅ Traffic light (9)

**Eksik olanlar:**
- ❌ Yaya geçidi
- ❌ No entry
- ❌ Speed limit
- ❌ Yield
- ❌ Ve 100+ diğer trafik işareti

## Çözüm: Özel Model Kullanımı

### Yöntem 1: HuggingFace (Önerilen)

1. **Model İndir:**
   ```bash
   # HuggingFace Hub'ı yükle
   pip install huggingface_hub
   
   # Model'i indir
   python download_traffic_sign_model.py
   ```

2. **Manuel İndirme:**
   - https://huggingface.co/models?search=yolov8+traffic+signs
   - Popüler model: `keremberke/yolov8m-traffic-sign-detection`
   - Model dosyasını (`best.pt`) `models/` klasörüne kaydet

3. **Config Güncelle:**
   ```python
   # config.py içinde:
   TRAFFIC_SIGN_CONFIG = {
       "custom_model_path": "models/best.pt",  # Model path
       # ...
   }
   ```

### Yöntem 2: Roboflow

1. **Roboflow'dan Dataset/Model:**
   - https://roboflow.com/datasets?q=traffic+signs
   - Traffic Signs dataset'ini bul
   - YOLOv8 formatında export et
   - Hazır model varsa kullan, yoksa eğit

2. **Model Eğitimi (Opsiyonel):**
   ```bash
   pip install roboflow
   # Roboflow'dan dataset indir ve model eğit
   ```

### Yöntem 3: Kendi Modelini Eğit

1. **Dataset Hazırla:**
   - TT100K, GTSRB veya kendi verilerin
   - YOLOv8 formatına dönüştür

2. **Model Eğit:**
   ```bash
   yolo train data=traffic_signs.yaml model=yolov8m.pt epochs=100 imgsz=640
   ```

## Mevcut Sistem (COCO)

Şu an sadece **stop sign** ve **traffic light** tespit edilebiliyor. Yaya geçidi, no entry gibi diğer tabelalar için **mutlaka özel model gerekiyor**.

## Hızlı Test

Özel model yüklendikten sonra:

```bash
python3 main.py --video data/youtube_video.mp4 --config balanced
```

Artık 100+ trafik işareti tespit edilecek!

## Model Önerileri

1. **keremberke/yolov8m-traffic-sign-detection** (HuggingFace)
   - 100+ trafik işareti class'ı
   - YOLOv8m tabanlı
   - İyi accuracy

2. **Roboflow Traffic Signs Dataset**
   - Çok sayıda dataset mevcut
   - Hazır model veya eğitilebilir

3. **TT100K Dataset**
   - 100,000+ trafik işareti görüntüsü
   - 200+ class

## Not

Özel model kullanmadan yaya geçidi, no entry gibi tabelalar **tespit edilemez** çünkü COCO dataset'inde bu class'lar yok!

