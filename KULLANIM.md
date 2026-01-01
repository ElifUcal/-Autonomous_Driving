# Hızlı Kullanım Kılavuzu

## YouTube Videosu ile Çalıştırma

### Yeni Video: https://www.youtube.com/watch?v=7HaJArMDKgI

Bu video için sistem varsayılan olarak:
- ✅ **İlk 10 dakikayı** alır
- ✅ **2x hızda** oynatır (5 dakikalık işlem süresi)

### Temel Kullanım

```bash
# En basit kullanım (varsayılan: 10 dakika, 2x hız)
python run_youtube.py https://www.youtube.com/watch?v=7HaJArMDKgI
```

### Özelleştirilmiş Kullanım

```bash
# Farklı süre ve hız ile
python run_youtube.py https://www.youtube.com/watch?v=7HaJArMDKgI --duration 5 --speed 1.5

# Çıktıyı kaydet
python run_youtube.py https://www.youtube.com/watch?v=7HaJArMDKgI --save
```

### Parametreler

- `--duration <dakika>`: Video süresi (varsayılan: 10 dakika)
- `--speed <kat>`: Oynatma hızı (varsayılan: 2.0 = 2x hız)
- `--save`: İşlenmiş videoyu kaydet

### Örnekler

```bash
# İlk 5 dakika, normal hız
python run_youtube.py https://www.youtube.com/watch?v=7HaJArMDKgI --duration 5 --speed 1.0

# İlk 15 dakika, 3x hız
python run_youtube.py https://www.youtube.com/watch?v=7HaJArMDKgI --duration 15 --speed 3.0

# Varsayılan (10 dakika, 2x hız) + kaydet
python run_youtube.py https://www.youtube.com/watch?v=7HaJArMDKgI --save
```

## Gereksinimler

- Python 3.8+
- Tüm Python bağımlılıkları (`pip install -r requirements.txt`)
- **ffmpeg** (video işleme için)
  - macOS: `brew install ffmpeg`
  - Linux: `sudo apt install ffmpeg`

## İşlem Adımları

1. Video YouTube'dan indirilir
2. Video işlenir (kırpılır ve hızlandırılır)
3. ADAS sistemi videoyu analiz eder
4. Sonuçlar ekranda gösterilir
5. (Opsiyonel) İşlenmiş video kaydedilir

## Çıktı

- İşlenmiş video: `data/youtube_video.mp4`
- ADAS çıktısı: `output/output_video.mp4` (--save ile)

