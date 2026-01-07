"""
Download Kaggle Traffic Sign Dataset and Convert to YOLOv8 Format

Kaggle Dataset: https://www.kaggle.com/datasets/ahemateja19bec1025/traffic-sign-dataset-classification
"""

import os
import json
import shutil
from pathlib import Path


def check_kaggle_credentials():
    """
    Kaggle credentials kontrolü
    """
    kaggle_dir = Path.home() / ".kaggle"
    kaggle_json = kaggle_dir / "kaggle.json"
    
    if not kaggle_json.exists():
        print("=" * 60)
        print("KAGGLE API SETUP GEREKLİ")
        print("=" * 60)
        print()
        print("1. Kaggle hesabına git: https://www.kaggle.com/account")
        print("2. 'API' sekmesine tıkla")
        print("3. 'Create New Token' ile kaggle.json indir")
        print("4. Dosyayı şuraya koy:")
        print(f"   {kaggle_dir}/kaggle.json")
        print()
        print("VEYA manuel indirme:")
        print("   https://www.kaggle.com/datasets/ahemateja19bec1025/traffic-sign-dataset-classification")
        print()
        return False
    return True


def download_kaggle_dataset():
    """
    Kaggle dataset'ini indir
    """
    try:
        import kaggle
    except ImportError:
        print("Kaggle paketi yüklü değil. Yükleniyor...")
        os.system("pip install kaggle")
        try:
            import kaggle
        except ImportError:
            print("ERROR: Kaggle paketi yüklenemedi. Manuel indirme yapın.")
            return None
    
    if not check_kaggle_credentials():
        return None
    
    dataset_name = "ahemateja19bec1025/traffic-sign-dataset-classification"
    download_path = "data/kaggle_traffic_signs"
    
    print("=" * 60)
    print("Kaggle Traffic Sign Dataset İndiriliyor...")
    print("=" * 60)
    print(f"Dataset: {dataset_name}")
    print(f"Download path: {download_path}")
    print()
    
    try:
        os.makedirs(download_path, exist_ok=True)
        
        # Dataset'i indir
        kaggle.api.dataset_download_files(
            dataset_name,
            path=download_path,
            unzip=True
        )
        
        print(f"✓ Dataset indirildi: {download_path}")
        return download_path
        
    except Exception as e:
        print(f"ERROR: Dataset indirilemedi: {e}")
        print("\nManuel indirme:")
        print(f"  https://www.kaggle.com/datasets/{dataset_name}")
        print(f"  Dataset'i '{download_path}' klasörüne koy")
        return None


def check_dataset_format(dataset_path):
    """
    Dataset formatını kontrol et (classification mı, detection mı?)
    """
    print("\nDataset formatı kontrol ediliyor...")
    
    if not os.path.exists(dataset_path):
        return None
    
    # Klasör yapısını kontrol et
    items = os.listdir(dataset_path)
    
    # Classification formatı: train/test klasörleri, her class için alt klasör
    # Detection formatı: images/, labels/, veya YOLO formatı
    
    structure = {
        "type": None,
        "classes": [],
        "image_count": 0
    }
    
    # Classification formatı kontrolü
    train_path = os.path.join(dataset_path, "Train")
    test_path = os.path.join(dataset_path, "Test")
    
    if os.path.exists(train_path):
        print("  ✓ Classification formatı tespit edildi")
        structure["type"] = "classification"
        
        # Class'ları bul
        if os.path.isdir(train_path):
            classes = [d for d in os.listdir(train_path) if os.path.isdir(os.path.join(train_path, d))]
            structure["classes"] = sorted(classes)
            
            # Image sayısını hesapla
            for cls in classes:
                cls_path = os.path.join(train_path, cls)
                if os.path.isdir(cls_path):
                    images = [f for f in os.listdir(cls_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
                    structure["image_count"] += len(images)
        
        print(f"  Classes: {len(structure['classes'])}")
        print(f"  Total images: {structure['image_count']}")
        return structure
    
    # YOLO formatı kontrolü
    images_path = os.path.join(dataset_path, "images")
    labels_path = os.path.join(dataset_path, "labels")
    
    if os.path.exists(images_path) and os.path.exists(labels_path):
        print("  ✓ YOLO formatı tespit edildi")
        structure["type"] = "yolo"
        return structure
    
    print("  ⚠ Bilinmeyen format")
    return structure


def convert_classification_to_yolo(dataset_path, structure, output_path="data/traffic_signs_yolo"):
    """
    Classification dataset'ini YOLO formatına dönüştür
    """
    print("\n" + "=" * 60)
    print("Classification -> YOLO Format Dönüşümü")
    print("=" * 60)
    print()
    print("NOT: Classification dataset'i object detection için uygun değil.")
    print("     Çünkü bounding box annotation'ları yok!")
    print()
    print("ÇÖZÜM:")
    print("  1. Roboflow veya LabelImg ile bounding box'ları çiz")
    print("  2. VEYA hazır YOLO formatında dataset bul")
    print("  3. VEYA bu dataset'i sadece classification için kullan")
    print()
    print("Geçici çözüm: Bu dataset'teki class isimlerini kullanarak")
    print("              mevcut model'e bilgi ekleyebiliriz, ama")
    print("              object detection yapamayız (bbox yok).")
    print()
    
    # Class mapping dosyası oluştur
    class_mapping = {i: cls for i, cls in enumerate(structure["classes"])}
    
    mapping_file = os.path.join(output_path, "class_mapping.json")
    os.makedirs(output_path, exist_ok=True)
    
    with open(mapping_file, "w") as f:
        json.dump(class_mapping, f, indent=2)
    
    print(f"✓ Class mapping kaydedildi: {mapping_file}")
    print(f"  Toplam {len(class_mapping)} class")
    
    return mapping_file


def find_yolo_model_for_dataset():
    """
    Bu dataset için hazır YOLOv8 modeli ara
    """
    print("\n" + "=" * 60)
    print("HAZIR MODEL ÖNERİLERİ")
    print("=" * 60)
    print()
    print("Bu dataset classification için, object detection için değil.")
    print("Object detection için hazır modeller:")
    print()
    print("1. HuggingFace:")
    print("   - keremberke/yolov8m-traffic-sign-detection")
    print("   - https://huggingface.co/keremberke/yolov8m-traffic-sign-detection")
    print()
    print("2. Roboflow:")
    print("   - https://roboflow.com/datasets?q=traffic+signs")
    print("   - Traffic Signs Detection dataset'lerini bul")
    print()
    print("3. Bu dataset'i kullanmak için:")
    print("   - LabelImg ile bounding box çiz (uzun sürer)")
    print("   - VEYA hazır YOLO formatında dataset bul")
    print()
    
    # HuggingFace model indirme önerisi
    print("ÖNERİLEN: HuggingFace model'ini kullan:")
    print("  python -c \"from huggingface_hub import hf_hub_download; ")
    print("  hf_hub_download(repo_id='keremberke/yolov8m-traffic-sign-detection', ")
    print("  filename='best.pt', local_dir='models')\"")
    print()


def main():
    """
    Ana fonksiyon
    """
    print("=" * 60)
    print("Kaggle Traffic Sign Dataset İndirici")
    print("=" * 60)
    print()
    
    # Dataset'i indir
    dataset_path = download_kaggle_dataset()
    
    if dataset_path:
        # Format kontrolü
        structure = check_dataset_format(dataset_path)
        
        if structure and structure["type"] == "classification":
            # Classification -> YOLO dönüşümü (sadece mapping)
            convert_classification_to_yolo(dataset_path, structure)
            find_yolo_model_for_dataset()
        elif structure and structure["type"] == "yolo":
            print("\n✓ Dataset zaten YOLO formatında!")
            print(f"  Model eğitimi için: yolov8 train data={dataset_path}/dataset.yaml")
        else:
            find_yolo_model_for_dataset()
    else:
        find_yolo_model_for_dataset()


if __name__ == "__main__":
    main()

