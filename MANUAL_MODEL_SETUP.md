# Manuel Model Kurulum Talimatları

## ❌ Sorun

HuggingFace model repository'leri bulunamıyor (401 hatası). Model private/gated olabilir veya repo adı değişmiş olabilir.

## ✅ Çözüm Seçenekleri

### Seçenek 1: Roboflow'dan Model İndir (ÖNERİLEN)

1. **Roboflow Universe'e git:**
   - https://roboflow.com/datasets?q=traffic+signs
   - Veya direkt: https://universe.roboflow.com/search?q=traffic+signs

2. **Bir dataset bul ve export et:**
   - "Traffic Signs Detection" gibi bir dataset seç
   - "Download" butonuna tıkla
   - Format: **YOLOv8** seç
   - Dataset'i indir

3. **Model Eğit veya Hazır Model Kullan:**
   ```bash
   # Eğer dataset'i indirdiyseniz:
   yolo train data=dataset/data.yaml model=yolov8m.pt epochs=100 imgsz=640
   
   # Veya Roboflow'dan hazır eğitilmiş model varsa kullan
   ```

4. **Model'i projeye entegre et:**
   - `models/best.pt` dosyasını `models/` klasörüne koy
   - `config.py` güncelle:
     ```python
     TRAFFIC_SIGN_CONFIG["custom_model_path"] = "models/best.pt"
     ```

### Seçenek 2: HuggingFace'den Manuel İndirme

1. **HuggingFace Models'e git:**
   - https://huggingface.co/models?search=yolov8+traffic+signs

2. **Uygun bir model bul:**
   - Public ve açık repository'ler ara
   - Örnek aramalar:
     - "yolov8 traffic sign"
     - "traffic sign detection"
     - "road sign yolo"

3. **Model dosyasını indir:**
   - Model sayfasına git
   - "Files" sekmesine tıkla
   - `best.pt` veya `yolov8*.pt` dosyasını indir
   - `models/best.pt` olarak kaydet

4. **Config güncelle:**
   ```python
   # config.py içinde:
   TRAFFIC_SIGN_CONFIG["custom_model_path"] = "models/best.pt"
   ```

### Seçenek 3: Kaggle Dataset ile Model Eğit

**⚠️ NOT:** Bu uzun sürer (1-2 hafta) çünkü bounding box'ları manuel çizmeniz gerekir.

1. **Kaggle dataset'ini indir:**
   ```bash
   python3 setup_kaggle_dataset.py
   ```

2. **Bounding box'ları çiz:**
   - LabelImg kur: `pip install labelImg`
   - Her görüntüde trafik işaretlerini işaretle
   - YOLO formatında annotation'lar oluştur

3. **Model eğit:**
   ```bash
   yolo train data=data/traffic_signs_yolo/dataset.yaml model=yolov8m.pt epochs=100 imgsz=640
   ```

### Seçenek 4: Mevcut COCO Modelini Kullan (GEÇİCİ)

Şu an sadece **stop sign** ve **traffic light** tespit edilebilir:
- ✅ Stop sign
- ✅ Traffic light
- ❌ Yaya geçidi (COCO'da yok)
- ❌ No entry (COCO'da yok)
- ❌ Speed limit (COCO'da yok)

Bu geçici bir çözüm, daha fazla tabela için özel model gerekli.

## 🎯 Hızlı Test

Model'i kurduktan sonra:

```bash
python3 main.py --video data/youtube_video.mp4 --config balanced
```

## 📝 Önerilen Yol

1. **Roboflow Universe**'den hazır dataset/model bul (en hızlı)
2. Veya **HuggingFace**'den manuel model indir
3. Kaggle dataset'i sadece son çare (çok uzun sürer)

