"""
Download Traffic Sign Detection Model

Bu script, trafik işaretleri için önceden eğitilmiş YOLOv8 modelini indirir.
Model 100+ trafik işareti class'ını destekler (yaya geçidi, no entry, speed limit, vb.)

Kaynaklar:
- Roboflow Universe: Traffic Signs datasets
- HuggingFace: Pre-trained YOLOv8 models
"""

import os
import sys

def download_roboflow_model():
    """
    Roboflow'dan trafik işareti modeli indir
    """
    try:
        from roboflow import Roboflow
        
        # Roboflow API key (opsiyonel - public datasets için gerekmez)
        # rf = Roboflow(api_key="YOUR_API_KEY")
        
        print("Roboflow trafik işareti modeli indirme...")
        print("NOT: Bu özellik için roboflow paketi gerekli: pip install roboflow")
        print("\nAlternatif: Manuel olarak HuggingFace'den model indirin:")
        print("  https://huggingface.co/models?search=yolov8+traffic+signs")
        
        return None
    except ImportError:
        print("Roboflow paketi yüklü değil. 'pip install roboflow' ile yükleyin.")
        return None

def download_huggingface_model():
    """
    HuggingFace'den trafik işareti modeli indir
    """
    try:
        from huggingface_hub import hf_hub_download
        
        print("HuggingFace'den trafik işareti modeli indiriliyor...")
        
        # Popüler trafik işareti modelleri
        model_id = "keremberke/yolov8m-traffic-sign-detection"  # Örnek model
        
        try:
            model_path = hf_hub_download(
                repo_id=model_id,
                filename="best.pt",
                local_dir="models",
                local_dir_use_symlinks=False
            )
            print(f"✓ Model indirildi: {model_path}")
            return model_path
        except Exception as e:
            print(f"Model indirilemedi: {e}")
            print("\nManuel indirme için:")
            print(f"  https://huggingface.co/{model_id}")
            return None
            
    except ImportError:
        print("huggingface_hub paketi yüklü değil.")
        print("İndirmek için: pip install huggingface_hub")
        print("\nVEYA manuel olarak model indirin:")
        print("  1. https://huggingface.co/models?search=yolov8+traffic+signs")
        print("  2. Model'i 'models/' klasörüne kaydedin")
        print("  3. config.py'de 'custom_model_path' ayarlayın")
        return None

def main():
    """
    Ana indirme fonksiyonu
    """
    print("=" * 60)
    print("Trafik İşareti Modeli İndirme Aracı")
    print("=" * 60)
    print()
    print("Bu model 100+ trafik işareti tespit edebilir:")
    print("  - Yaya geçidi")
    print("  - No entry")
    print("  - Speed limit")
    print("  - Stop sign")
    print("  - Yield")
    print("  - Ve daha fazlası...")
    print()
    
    # Models klasörü oluştur
    os.makedirs("models", exist_ok=True)
    
    # HuggingFace'den indirmeyi dene
    model_path = download_huggingface_model()
    
    if model_path:
        print(f"\n✓ Model başarıyla indirildi!")
        print(f"  Model path: {model_path}")
        print(f"\nconfig.py'yi güncelleyin:")
        print(f'  TRAFFIC_SIGN_CONFIG["custom_model_path"] = "{model_path}"')
    else:
        print("\n" + "=" * 60)
        print("MANUEL İNDİRME TALİMATLARI")
        print("=" * 60)
        print()
        print("1. HuggingFace'den model indirin:")
        print("   https://huggingface.co/models?search=yolov8+traffic+signs")
        print()
        print("2. Popüler modeller:")
        print("   - keremberke/yolov8m-traffic-sign-detection")
        print("   - search: 'yolov8 traffic signs'")
        print()
        print("3. Model dosyasını (best.pt veya yolov8*.pt) 'models/' klasörüne kaydedin")
        print()
        print("4. config.py'yi güncelleyin:")
        print('   TRAFFIC_SIGN_CONFIG["custom_model_path"] = "models/best.pt"')
        print()
        print("VEYA")
        print()
        print("Roboflow'dan indirin:")
        print("  1. https://roboflow.com/datasets?q=traffic+signs")
        print("  2. Dataset'i export edin (YOLOv8 format)")
        print("  3. Model'i eğitin veya hazır model'i kullanın")

if __name__ == "__main__":
    main()

