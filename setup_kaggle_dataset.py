"""
Kaggle Traffic Sign Dataset Kurulum Scripti

Bu script Kaggle dataset'ini indirir ve YOLO formatına dönüştürmek için
hazırlık yapar. NOT: Classification dataset'i olduğundan bounding box'lar
manuel olarak çizilmesi gerekir (LabelImg ile).
"""

import os
import json
import shutil
from pathlib import Path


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
            print("ERROR: Kaggle paketi yüklenemedi.")
            print("\nManuel kurulum:")
            print("  1. pip install kaggle")
            print("  2. https://www.kaggle.com/account -> API -> Create New Token")
            print("  3. kaggle.json dosyasını ~/.kaggle/ klasörüne koy")
            return None
    
    # Kaggle credentials kontrolü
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
        print(f"4. Dosyayı şuraya koy: {kaggle_json}")
        print()
        print("VEYA manuel indirme:")
        print("  https://www.kaggle.com/datasets/ahemateja19bec1025/traffic-sign-dataset-classification")
        print("  Dataset'i 'data/kaggle_traffic_signs/' klasörüne koy")
        return None
    
    dataset_name = "ahemateja19bec1025/traffic-sign-dataset-classification"
    download_path = "data/kaggle_traffic_signs"
    
    print("=" * 60)
    print("Kaggle Traffic Sign Dataset İndiriliyor...")
    print("=" * 60)
    print(f"Dataset: {dataset_name}")
    print(f"Download path: {download_path}")
    print()
    print("⚠️  NOT: Bu dataset CLASSIFICATION için, OBJECT DETECTION için değil!")
    print("     Bounding box'lar yok, sadece class etiketleri var.")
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


def analyze_dataset(dataset_path):
    """
    Dataset yapısını analiz et
    """
    print("\n" + "=" * 60)
    print("Dataset Analizi")
    print("=" * 60)
    
    train_path = os.path.join(dataset_path, "Train")
    test_path = os.path.join(dataset_path, "Test")
    
    if not os.path.exists(train_path):
        print("⚠️ Train klasörü bulunamadı!")
        return None
    
    # Class'ları bul
    classes = sorted([d for d in os.listdir(train_path) 
                     if os.path.isdir(os.path.join(train_path, d))])
    
    print(f"\n✓ Toplam {len(classes)} class bulundu")
    print(f"\nClass'lar:")
    for i, cls in enumerate(classes[:10]):  # İlk 10'u göster
        cls_path = os.path.join(train_path, cls)
        images = [f for f in os.listdir(cls_path) 
                 if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        print(f"  {i+1}. {cls}: {len(images)} görüntü")
    
    if len(classes) > 10:
        print(f"  ... ve {len(classes)-10} class daha")
    
    # Class mapping oluştur
    class_mapping = {i: cls for i, cls in enumerate(classes)}
    mapping_file = os.path.join(dataset_path, "class_mapping.json")
    
    with open(mapping_file, "w") as f:
        json.dump(class_mapping, f, indent=2)
    
    print(f"\n✓ Class mapping kaydedildi: {mapping_file}")
    
    return {
        "classes": classes,
        "class_mapping": class_mapping,
        "train_path": train_path,
        "test_path": test_path,
        "mapping_file": mapping_file
    }


def create_yolo_structure(dataset_path, analysis):
    """
    YOLO formatı için klasör yapısı oluştur (annotation'lar manuel)
    """
    yolo_path = "data/traffic_signs_yolo"
    
    print("\n" + "=" * 60)
    print("YOLO Formatı Hazırlığı")
    print("=" * 60)
    print()
    print("⚠️  ÖNEMLİ: Bu dataset CLASSIFICATION için!")
    print("     Object detection için bounding box'ları MANUEL çizmeniz gerekir.")
    print()
    print("Yapılacaklar:")
    print("  1. LabelImg kur: pip install labelImg")
    print("  2. Her görüntüde bounding box çiz")
    print("  3. YOLO formatında annotation dosyaları oluştur")
    print("  4. Model eğit: yolo train data=dataset.yaml model=yolov8m.pt")
    print()
    print("Süre tahmini: 1-2 hafta (binlerce görüntü)")
    print()
    print("Alternatif: Hazır YOLO modeli kullan (önerilen)")
    print("  python3 setup_traffic_sign_model.py")
    print()
    
    # YOLO klasör yapısı oluştur
    os.makedirs(os.path.join(yolo_path, "images", "train"), exist_ok=True)
    os.makedirs(os.path.join(yolo_path, "images", "val"), exist_ok=True)
    os.makedirs(os.path.join(yolo_path, "labels", "train"), exist_ok=True)
    os.makedirs(os.path.join(yolo_path, "labels", "val"), exist_ok=True)
    
    # dataset.yaml oluştur
    yaml_content = f"""# Traffic Signs Dataset - YOLO Format
path: {os.path.abspath(yolo_path)}
train: images/train
val: images/val

nc: {len(analysis['classes'])}
names:
"""
    for i, cls in enumerate(analysis['classes']):
        yaml_content += f"  {i}: {cls}\n"
    
    yaml_file = os.path.join(yolo_path, "dataset.yaml")
    with open(yaml_file, "w") as f:
        f.write(yaml_content)
    
    print(f"✓ YOLO klasör yapısı oluşturuldu: {yolo_path}")
    print(f"✓ dataset.yaml oluşturuldu: {yaml_file}")
    print()
    print("Sonraki adımlar:")
    print(f"  1. Görüntüleri {yolo_path}/images/train/ klasörüne kopyala")
    print(f"  2. LabelImg ile bounding box çiz")
    print(f"  3. Annotation'ları {yolo_path}/labels/train/ klasörüne kaydet")
    print(f"  4. Model eğit: yolo train data={yaml_file} model=yolov8m.pt epochs=100")


def main():
    """
    Ana fonksiyon
    """
    print("=" * 60)
    print("Kaggle Traffic Sign Dataset Kurulumu")
    print("=" * 60)
    print()
    
    # Dataset'i indir
    dataset_path = download_kaggle_dataset()
    
    if dataset_path:
        # Dataset'i analiz et
        analysis = analyze_dataset(dataset_path)
        
        if analysis:
            # YOLO formatı hazırlığı
            create_yolo_structure(dataset_path, analysis)
    
    print("\n" + "=" * 60)
    print("NOT")
    print("=" * 60)
    print()
    print("Bu dataset CLASSIFICATION için, OBJECT DETECTION için değil.")
    print("Bounding box'ları manuel çizmek çok uzun sürer.")
    print()
    print("ÖNERİLEN: Hazır YOLO modeli kullanın:")
    print("  python3 setup_traffic_sign_model.py")


if __name__ == "__main__":
    main()

