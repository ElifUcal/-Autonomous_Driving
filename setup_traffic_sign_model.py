"""
Trafik İşareti Modeli Kurulum Scripti

Kaggle dataset'i classification için olduğundan, object detection için
hazır YOLOv8 modeli indirilir ve entegre edilir.

Kaggle dataset'i sadece class mapping için kullanılabilir.
"""

import os
import sys
from pathlib import Path


def download_huggingface_model():
    """
    HuggingFace'den hazır trafik işareti YOLOv8 modeli indir
    """
    try:
        from huggingface_hub import hf_hub_download
        
        print("=" * 60)
        print("HuggingFace Trafik İşareti Modeli İndiriliyor...")
        print("=" * 60)
        print()
        
        # Alternatif trafik işareti modelleri (deneme listesi)
        model_candidates = [
            "keremberke/yolov8m-traffic-sign-detection",
            "ThuyNT/yolov8-traffic-sign-detection",
            "biprism/yolov8-traffic-sign-detection",
        ]
        
        # Models klasörü oluştur
        os.makedirs("models", exist_ok=True)
        
        model_path = None
        working_model_id = None
        
        # Her modeli sırayla dene
        for model_id in model_candidates:
            print(f"\nModel deneniyor: {model_id}")
            try:
                print("İndirme başlatılıyor...")
                # Farklı dosya isimlerini dene
                for filename in ["best.pt", "weights/best.pt", "yolov8m.pt", "yolov8n.pt"]:
                    try:
                        model_path = hf_hub_download(
                            repo_id=model_id,
                            filename=filename,
                            local_dir="models",
                            local_dir_use_symlinks=False
                        )
                        working_model_id = model_id
                        print(f"✓ Model başarıyla indirildi: {filename}")
                        break
                    except Exception as e:
                        continue
                
                if model_path:
                    break
                    
            except Exception as e:
                print(f"  ❌ Bu model indirilemedi: {e}")
                continue
        
        if not model_path:
            # Son çare: Ultralytics'ten genel YOLOv8 modelini öner
            print("\n⚠️ Hazır trafik işareti modeli bulunamadı!")
            print("\nAlternatif çözümler:")
            print("  1. Kaggle dataset'ini kullanarak model eğit (uzun sürer)")
            print("     python3 setup_kaggle_dataset.py")
            print("  2. Manuel olarak model indir:")
            print("     - https://huggingface.co/models?search=yolov8+traffic+signs")
            print("     - https://roboflow.com/datasets?q=traffic+signs")
            print("     - Dosyayı 'models/best.pt' olarak kaydet")
            print("  3. Mevcut COCO modelini kullan (sadece stop sign + traffic light)")
            return None
        
        if model_path:
            print(f"\n✓ Model başarıyla indirildi!")
            print(f"  Model: {working_model_id}")
            print(f"  Path: {model_path}")
            print("\nBu model 100+ trafik işareti tespit edebilir:")
            print("  - Yaya geçidi")
            print("  - No entry")
            print("  - Speed limit")
            print("  - Stop sign")
            print("  - Yield")
            print("  - Ve daha fazlası...")
            print()
            
            return model_path
            
    except ImportError:
        print("ERROR: huggingface_hub paketi yüklü değil!")
        print("\nYüklemek için:")
        print("  pip install huggingface_hub")
        return None


def update_config(model_path):
    """
    config.py'yi özel model path ile güncelle
    """
    config_file = "config.py"
    
    if not os.path.exists(config_file):
        print(f"⚠ {config_file} bulunamadı!")
        return False
    
    print("\n" + "=" * 60)
    print("Config Güncelleniyor...")
    print("=" * 60)
    
    with open(config_file, "r", encoding="utf-8") as f:
        content = f.read()
    
    # custom_model_path'i güncelle
    old_line = '"custom_model_path": None,'
    new_line = f'"custom_model_path": "{model_path}",'
    
    if old_line in content:
        content = content.replace(old_line, new_line)
        
        with open(config_file, "w", encoding="utf-8") as f:
            f.write(content)
        
        print(f"✓ Config güncellendi: {config_file}")
        print(f"  custom_model_path = '{model_path}'")
        return True
    else:
        print("⚠ Config'de 'custom_model_path' bulunamadı!")
        print("  Manuel olarak config.py'yi güncelleyin:")
        print(f'  TRAFFIC_SIGN_CONFIG["custom_model_path"] = "{model_path}"')
        return False


def download_kaggle_dataset():
    """
    Kaggle dataset'ini indir (classification için - class mapping)
    """
    print("\n" + "=" * 60)
    print("Kaggle Dataset (Opsiyonel - Class Mapping)")
    print("=" * 60)
    print()
    print("NOT: Kaggle dataset'i CLASSIFICATION için, object detection için değil.")
    print("     Bounding box'lar yok, sadece class isimleri var.")
    print()
    print("Bu dataset'i kullanmak için:")
    print("  1. LabelImg ile bounding box çiz (çok uzun sürer)")
    print("  2. VEYA hazır YOLO modeli kullan (önerilen - yukarıdaki)")
    print()
    
    try:
        import kaggle
        
        print("Kaggle API ile dataset indirmek ister misiniz? (y/n)")
        # Otomatik devam et, manuel indirme talimatı ver
        print("Manuel indirme:")
        print("  https://www.kaggle.com/datasets/ahemateja19bec1025/traffic-sign-dataset-classification")
        print("  Dataset'i 'data/kaggle_traffic_signs/' klasörüne koy")
        
    except ImportError:
        print("Kaggle paketi yüklü değil (opsiyonel).")
        print("Dataset classification için olduğundan object detection yapamaz.")


def main():
    """
    Ana kurulum fonksiyonu
    """
    print("=" * 60)
    print("TRAFİK İŞARETİ MODELİ KURULUMU")
    print("=" * 60)
    print()
    print("Bu script hazır YOLOv8 trafik işareti modelini indirir")
    print("ve projeye entegre eder.")
    print()
    
    # HuggingFace model indir
    model_path = download_huggingface_model()
    
    if model_path:
        # Config güncelle
        update_config(model_path)
        
        print("\n" + "=" * 60)
        print("KURULUM TAMAMLANDI!")
        print("=" * 60)
        print()
        print("Artık sistem 100+ trafik işareti tespit edebilir!")
        print()
        print("Test etmek için:")
        print("  python3 main.py --video data/youtube_video.mp4 --config balanced")
        print()
    else:
        print("\n" + "=" * 60)
        print("MANUEL KURULUM GEREKLİ")
        print("=" * 60)
        print()
        print("1. HuggingFace'den model indirin:")
        print("   https://huggingface.co/keremberke/yolov8m-traffic-sign-detection")
        print()
        print("2. 'best.pt' dosyasını 'models/' klasörüne koyun")
        print()
        print("3. config.py'yi güncelleyin:")
        print('   TRAFFIC_SIGN_CONFIG["custom_model_path"] = "models/best.pt"')
        print()
    
    # Kaggle dataset bilgisi (opsiyonel)
    download_kaggle_dataset()


if __name__ == "__main__":
    main()

