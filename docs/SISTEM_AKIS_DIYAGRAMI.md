# Sistem Akış Diyagramı

## Genel Sistem Akışı

```
┌─────────────────────────────────────────────────────────────┐
│                    BAŞLANGIÇ                                │
│              (Video/Webcam Girdisi)                         │
└────────────────────┬────────────────────────────────────────┘
                     │
                     ▼
        ┌────────────────────────┐
        │   Frame Okuma          │
        │   (cv2.VideoCapture)   │
        └──────────┬─────────────┘
                   │
                   ▼
    ┌───────────────────────────────┐
    │   Her Frame İçin İşleme       │
    └───────────┬───────────────────┘
                │
                ▼
    ┌───────────────────────────────┐
    │   PARALEL MODÜL İŞLEME        │
    └───────────┬───────────────────┘
                │
    ┌───────────┼───────────┬──────────────┐
    │           │           │              │
    ▼           ▼           ▼              ▼
┌────────┐ ┌─────────┐ ┌──────────┐ ┌──────────┐
│Modül 1 │ │Modül 2  │ │Modül 3   │ │Modül 4   │
│Şerit   │ │Trafik   │ │Nesne     │ │Karar     │
│Takibi  │ │Levhası  │ │Tespiti   │ │Motoru    │
└────┬───┘ └────┬────┘ └────┬─────┘ └────┬─────┘
     │          │           │            │
     └──────────┼───────────┼────────────┘
                │           │
                ▼           ▼
        ┌───────────────────────┐
        │   BİLGİ TOPLAMA       │
        │   (lane_info,         │
        │    sign_info,         │
        │    detection_info)    │
        └───────────┬───────────┘
                    │
                    ▼
        ┌───────────────────────┐
        │   KARAR MOTORU        │
        │   (Decision Engine)   │
        └───────────┬───────────┘
                    │
                    ▼
        ┌───────────────────────┐
        │   UYARI ÜRETİMİ       │
        │   (warnings, info)    │
        └───────────┬───────────┘
                    │
                    ▼
        ┌───────────────────────┐
        │   GÖRSELLEŞTİRME      │
        │   (HUD Overlay)       │
        └───────────┬───────────┘
                    │
                    ▼
        ┌───────────────────────┐
        │   ÇIKTI FRAME         │
        └───────────┬───────────┘
                    │
                    ▼
        ┌───────────────────────┐
        │   GÖSTERİM/KAYIT      │
        │   (cv2.imshow/write)  │
        └───────────┬───────────┘
                    │
                    ▼
            ┌───────────────┐
            │  Son Frame?   │
            └───────┬───────┘
                    │
            ┌───────┴───────┐
            │               │
         Hayır             Evet
            │               │
            ▼               ▼
    ┌───────────┐   ┌──────────────┐
    │Bir Sonraki│   │   BİTİŞ      │
    │Frame'e Dön│   │              │
    └───────────┘   └──────────────┘
```

---

## Modül 1: Şerit Takibi Detaylı Akış

```
┌─────────────────┐
│   RGB Frame     │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ Grayscale       │
│ Dönüşümü        │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ Perspective     │
│ Transform       │
│ (Bird's Eye)    │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ Gaussian Blur   │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ Canny Edge      │
│ Detection       │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ ROI Mask        │
│ (Alt bölge)     │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ Hough Transform │
│ (Çizgi Tespiti) │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ Şerit Filtreleme│
│ (Slope-based)   │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ Ortalama        │
│ Hesaplama       │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ Offset          │
│ Hesaplama       │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ lane_info       │
│ (offset, lanes) │
└─────────────────┘
```

---

## Modül 2: Trafik Levhası/Işık Tanıma Akışı

```
┌─────────────────┐
│   RGB Frame     │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ YOLOv8          │
│ Inference       │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ NMS             │
│ (Non-Max        │
│  Suppression)   │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ Sınıf Filtreleme│
│ (Trafik levhası │
│  / ışık)        │
└────────┬────────┘
         │
         ▼
    ┌────┴────┐
    │         │
    ▼         ▼
┌───────┐ ┌──────────────┐
│Trafik │ │Trafik Işığı  │
│Levhası│ │              │
└───┬───┘ └──────┬───────┘
    │            │
    │            ▼
    │     ┌──────────────┐
    │     │ROI Extraction│
    │     └──────┬───────┘
    │            │
    │            ▼
    │     ┌──────────────┐
    │     │HSV Conversion│
    │     └──────┬───────┘
    │            │
    │            ▼
    │     ┌──────────────┐
    │     │Renk Analizi  │
    │     │(Red/Yellow/  │
    │     │ Green)       │
    │     └──────┬───────┘
    │            │
    └────────────┼──────────┐
                 │          │
                 ▼          ▼
        ┌─────────────────────┐
        │   sign_info         │
        │   (signs, lights,   │
        │    speed_limit)     │
        └─────────────────────┘
```

---

## Modül 3: Nesne Tespiti Akışı

```
┌─────────────────┐
│   RGB Frame     │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ YOLOv8          │
│ Inference       │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ NMS             │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ Bounding Box    │
│ ve Sınıf        │
│ Çıkarımı        │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ Mesafe Tahmini  │
│ (Bbox height    │
│  tabanlı)       │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ Risk Analizi    │
│ (Güvenli mesafe │
│  kontrolü)      │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ detection_info  │
│ (vehicles,      │
│  pedestrians,   │
│  distances)     │
└─────────────────┘
```

---

## Karar Motoru (Decision Engine) Akışı

```
┌─────────────────────────────────┐
│   Girdi:                        │
│   - lane_info                   │
│   - sign_info                   │
│   - detection_info              │
└─────────────┬───────────────────┘
              │
              ▼
    ┌───────────────────┐
    │ Kural Kontrolü    │
    └─────────┬─────────┘
              │
    ┌─────────┼─────────┬─────────┐
    │         │         │         │
    ▼         ▼         ▼         ▼
┌──────┐ ┌────────┐ ┌──────┐ ┌──────┐
│Şerit │ │Trafik  │ │Yakın │ │Stop  │
│Sapma │ │Işığı   │ │Nesne │ │İşareti│
└──┬───┘ └───┬────┘ └──┬───┘ └──┬───┘
   │         │         │        │
   └─────────┼─────────┼────────┘
             │         │
             ▼         ▼
    ┌──────────────────────┐
    │ Uyarı Önceliklendirme│
    └──────────┬───────────┘
               │
               ▼
    ┌──────────────────────┐
    │ Cooldown Kontrolü    │
    │ (Tekrarları önle)    │
    └──────────┬───────────┘
               │
               ▼
    ┌──────────────────────┐
    │ warnings, info       │
    │ (Çıktı)              │
    └──────────────────────┘
```

---

## Görselleştirme (HUD) Akışı

```
┌─────────────────┐
│ İşlenmiş Frame  │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ Uyarı Overlay   │
│ (Kırmızı metin) │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ Bilgi Panel     │
│ (Lane offset,   │
│  Speed limit)   │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ FPS Gösterimi   │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ Final Frame     │
│ (HUD ile)       │
└─────────────────┘
```

---

## Veri Akışı Diyagramı

```
Frame (640x480)
    │
    ├─→ Lane Detector
    │      │
    │      └─→ lane_info {
    │              offset: -25 px,
    │              lanes: {...},
    │              departure: False
    │           }
    │
    ├─→ Traffic Sign Detector
    │      │
    │      └─→ sign_info {
    │              signs: ["Stop"],
    │              traffic_lights: [...],
    │              traffic_light_state: "red"
    │           }
    │
    └─→ Object Detector
           │
           └─→ detection_info {
                   vehicles: [...],
                   pedestrians: [...],
                   closest_vehicle: {...},
                   warnings: ["Close vehicle"]
                }
                    │
                    ▼
        Decision Engine
                    │
                    └─→ warnings: ["Kırmızı Işık - Dur", "Hız Düşür"],
                        info: {lane_offset: -25, speed_limit: 50, ...}
                    │
                    ▼
        Visualization (HUD)
                    │
                    └─→ Final Frame (annotated)
```

---

## Modül İletişim Protokolü

Her modül bağımsız çalışır ve standart format ile bilgi döndürür:

**Lane Info:**
```python
{
    "offset": int,        # Piksel cinsinden offset
    "lanes": dict,        # Sol, sağ, merkez çizgiler
    "departure": bool     # Şerit sapması var mı?
}
```

**Sign Info:**
```python
{
    "signs": list,                    # Tespit edilen levhalar
    "traffic_lights": list,           # Tespit edilen ışıklar
    "traffic_light_state": str,       # "red", "yellow", "green"
    "speed_limit": int,               # Hız sınırı
    "stop_sign": bool                 # Dur işareti var mı?
}
```

**Detection Info:**
```python
{
    "vehicles": list,                 # Tespit edilen araçlar
    "pedestrians": list,              # Tespit edilen yayalar
    "bicycles": list,                 # Tespit edilen bisikletler
    "closest_vehicle": dict,          # En yakın araç
    "closest_pedestrian": dict,       # En yakın yaya
    "warnings": list                  # Mesafe tabanlı uyarılar
}
```

---

**Not:** Tüm modüller paralel çalışabilir (threading/multiprocessing ile optimize edilebilir).

