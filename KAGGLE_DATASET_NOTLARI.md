# Kaggle Traffic Sign Dataset Kullanımı

## ⚠️ ÖNEMLİ NOT

**Kaggle dataset'i CLASSIFICATION için, OBJECT DETECTION için değil!**

Dataset: https://www.kaggle.com/datasets/ahemateja19bec1025/traffic-sign-dataset-classification

### Sorun

- ✅ Classification dataset'i: Görüntü + class etiketi var
- ❌ Object detection dataset'i: Görüntü + **bounding box** + class etiketi gerekli
- ❌ Bu dataset'te **bounding box yok!**

### Çözüm Seçenekleri

#### 1. ✅ ÖNERİLEN: Hazır YOLOv8 Modeli Kullan

```bash
# Model indirme scripti çalıştır
python3 setup_traffic_sign_model.py

# VEYA manuel:
# 1. https://huggingface.co/keremberke/yolov8m-traffic-sign-detection
# 2. 'best.pt' dosyasını 'models/' klasörüne indir
# 3. config.py'yi güncelle: "custom_model_path": "models/best.pt"
```

**Avantajları:**
- ✅ Hemen kullanılabilir
- ✅ 100+ trafik işareti class'ı
- ✅ Bounding box'lar hazır
- ✅ Object detection için optimize edilmiş

#### 2. Kaggle Dataset'i YOLO Formatına Dönüştür (UZUN SÜRER)

Eğer Kaggle dataset'ini kullanmak isterseniz:

**Adımlar:**

1. **Dataset'i İndir:**
   ```bash
   # Kaggle API ile (öncelikle kaggle.json gerekli)
   pip install kaggle
   kaggle datasets download -d ahemateja19bec1025/traffic-sign-dataset-classification
   unzip traffic-sign-dataset-classification.zip -d data/kaggle_traffic_signs
   ```

2. **Bounding Box'ları Çiz:**
   - LabelImg kullanarak her görüntüde bounding box çiz
   - YOLO formatında annotation dosyaları oluştur
   - Bu işlem **çok uzun sürer** (binlerce görüntü)

3. **YOLO Dataset Formatı:**
   ```
   dataset/
     images/
       train/
         image1.jpg
         image2.jpg
       val/
     labels/
       train/
         image1.txt  # class_id center_x center_y width height (normalized)
         image2.txt
       val/
     dataset.yaml  # Class definitions
   ```

4. **Model Eğit:**
   ```bash
   yolo train data=dataset/dataset.yaml model=yolov8m.pt epochs=100 imgsz=640
   ```

**Süre tahmini:** 1-2 hafta (manuel annotation)

#### 3. Kaggle Dataset'i Classification için Kullan

Eğer sadece **classification** yapmak isterseniz (nesne tespiti değil):

```python
# Örnek: Görüntüyü classify et
from ultralytics import YOLO

# Classification modeli eğit
model = YOLO('yolov8n-cls.pt')  # Classification modeli
results = model.train(data='data/kaggle_traffic_signs/Train', epochs=50)
```

**Ancak:** Bu sadece görüntüyü classify eder, bounding box tespit edemez!

## 📊 Dataset Yapısı

Kaggle dataset'i genellikle şu yapıda:

```
Train/
  Class1/
    image1.jpg
    image2.jpg
  Class2/
    ...
Test/
  Class1/
    ...
  Class2/
    ...
```

## 🎯 ÖNERİ

**Projeniz object detection istediğinden, hazır YOLOv8 modelini kullanın:**

```bash
python3 setup_traffic_sign_model.py
```

Bu script:
1. ✅ HuggingFace'den hazır model indirir
2. ✅ config.py'yi otomatik günceller
3. ✅ 100+ trafik işareti tespiti yapar

**Kaggle dataset'i sadece class mapping için kullanılabilir, ama object detection yapamaz!**

