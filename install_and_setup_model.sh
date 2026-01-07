#!/bin/bash
# Trafik İşareti Modeli Kurulum Scripti

echo "============================================================"
echo "TRAFİK İŞARETİ MODELİ KURULUMU"
echo "============================================================"
echo ""

# Venv aktif et
if [ -d "venv" ]; then
    echo "✓ Virtual environment bulundu"
    source venv/bin/activate
else
    echo "⚠ Virtual environment bulunamadı, sistem Python kullanılıyor"
fi

# HuggingFace Hub yükle
echo ""
echo "1. huggingface_hub paketi yükleniyor..."
pip install huggingface_hub --quiet

if [ $? -ne 0 ]; then
    echo "❌ Paket yüklenemedi. Manuel yükleyin:"
    echo "   pip install huggingface_hub"
    exit 1
fi

echo "✓ huggingface_hub yüklendi"
echo ""

# Model indir
echo "2. Trafik işareti modeli indiriliyor..."
python3 setup_traffic_sign_model.py

echo ""
echo "============================================================"
echo "KURULUM TAMAMLANDI!"
echo "============================================================"
echo ""
echo "Test için:"
echo "  python3 main.py --video data/youtube_video.mp4 --config balanced"
echo ""

