# Trafik İşareti Tespiti - Çözüm Rehberi

## ❌ Mevcut Sorun

HuggingFace modelleri bulunamıyor (401 hatası). Bu modeller private/gated olabilir veya repo adları değişmiş olabilir.

## ✅ ÇÖZÜM SEÇENEKLERİ

### 🎯 Seçenek 1: Roboflow Universe (EN ÖNERİLEN - HIZLI)

**Adımlar:**

1. **Roboflow Universe'e git:**
   ```
   https://universe.roboflow.com/search?q=traffic+signs
   ```

2. **Dataset bul:**
   - "Traffic Signs Detection" dataset'lerini ara
   - Public ve download edilebilir olanları seç

3. **Model İndir/Eğit:**
   - Roboflow'da bazı dataset'ler hazır eğitilmiş model içerir
   - Veya dataset'i export edip kendi modelini eğit

4. **Model'i Projeye Ekle:**
   ```bash
   # models/ klasörüne best.pt koy
   cp downloaded_model.pt models/best.pt
   ```

5. **Config Güncelle:**
   ```python
   # config.py içinde:
   TRAFFIC_SIGN_CONFIG["custom_model_path"] = "models/best.pt"
   ```

### 🔍 Seçenek 2: HuggingFace Manuel Arama

**Adımlar:**

1. **HuggingFace'de ara:**
   ```
   https://huggingface.co/models?search=yolov8+traffic+signs
   ```

2. **Farklı arama terimleri dene:**
   - "yolov8 traffic sign detection"
   - "road sign detection yolo"
   - "traffic sign recognition yolo"

3. **Public repository bul:**
   - Private/gated olmayan model ara
   - "Files" sekmesinden model dosyasını indir

4. **Kurulum:**
   ```bash
   # models/ klasörüne koy
   mv downloaded_file.pt models/best.pt
   
   # config.py güncelle
   # TRAFFIC_SIGN_CONFIG["custom_model_path"] = "models/best.pt"
   ```

### 📦 Seçenek 3: Kaggle Dataset (UZUN SÜRER)

**⚠️ DİKKAT:** Bu yöntem 1-2 hafta sürebilir çünkü bounding box'ları manuel çizmeniz gerekir.

**Adımlar:**

1. **Dataset'i indir:**
   ```bash
   python3 setup_kaggle_dataset.py
   ```

2. **Bounding box'ları çiz (LabelImg):**
   ```bash
   pip install labelImg
   labelImg  # GUI açılır
   ```
   - Her görüntüde trafik işaretlerini işaretle
   - YOLO formatında kaydet

3. **Model eğit:**
   ```bash
   yolo train data=data/traffic_signs_yolo/dataset.yaml \
            model=yolov8m.pt \
            epochs=100 \
            imgsz=640
   ```

4. **Eğitilmiş model'i kullan:**
   - `runs/detect/train/weights/best.pt` dosyasını `models/best.pt` olarak kopyala
   - Config güncelle

### 🔧 Seçenek 4: Mevcut COCO Modeli (GEÇİCİ)

**Şu an çalışan:**
- ✅ Stop sign (class 11)
- ✅ Traffic light (class 9)

**Çalışmayan:**
- ❌ Yaya geçidi
- ❌ No entry
- ❌ Speed limit
- ❌ Diğer tabelalar

Bu geçici bir çözüm. Daha fazla tabela için özel model gerekli.

## 📋 Hızlı Başlangıç

### Model Bulduktan Sonra:

```bash
# 1. Model'i models/ klasörüne koy
cp your_model.pt models/best.pt

# 2. Config güncelle
# config.py içinde: "custom_model_path": "models/best.pt"

# 3. Test et
python3 main.py --video data/youtube_video.mp4 --config balanced
```

## 🎯 ÖNERİLEN YOL

1. **İLK:** Roboflow Universe'den hazır model/dataset bul (en hızlı)
2. **İKİNCİ:** HuggingFace'den manuel model ara
3. **SON ÇARE:** Kaggle dataset ile model eğit (uzun sürer)

## 📝 Notlar

- Kaggle dataset'i **CLASSIFICATION** için, **OBJECT DETECTION** için değil
- Bounding box'lar yok, sadece class etiketleri var
- Object detection için bounding box'ları manuel çizmek gerekir
- Bu yüzden hazır model kullanmak çok daha pratik

## 🔗 Faydalı Linkler

- Roboflow Universe: https://universe.roboflow.com/search?q=traffic+signs
- HuggingFace Models: https://huggingface.co/models?search=yolov8+traffic+signs
- Kaggle Dataset: https://www.kaggle.com/datasets/ahemateja19bec1025/traffic-sign-dataset-classification
- LabelImg (Annotation Tool): https://github.com/heartexlabs/labelImg

