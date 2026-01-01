# GitHub'a Push Komutları

## Adım Adım Terminal Komutları

### 1. Proje klasörüne git
```bash
cd "/Users/elifnazucal/Desktop/Görüntü işleme Projesi"
```

### 2. Git repository initialize et
```bash
git init
```

### 3. Tüm dosyaları stage'e ekle
```bash
git add .
```

### 4. İlk commit yap
```bash
git commit -m "Initial commit: Otonom Araç Görme ve Sürüş Destek Sistemi"
```

### 5. Ana branch'i main olarak ayarla (eğer master ise)
```bash
git branch -M main
```

### 6. GitHub remote repository'yi ekle
```bash
git remote add origin https://github.com/ElifUcal/-Autonomous_Driving.git
```

### 7. Dosyaları GitHub'a push et
```bash
git push -u origin main
```

---

## Tek Seferde Çalıştırılabilir Komutlar

```bash
cd "/Users/elifnazucal/Desktop/Görüntü işleme Projesi" && \
git init && \
git add . && \
git commit -m "Initial commit: Otonom Araç Görme ve Sürüş Destek Sistemi" && \
git branch -M main && \
git remote add origin https://github.com/ElifUcal/-Autonomous_Driving.git && \
git push -u origin main
```

---

## Notlar

- İlk push'ta GitHub kullanıcı adı ve şifre/token isteyebilir
- Eğer 2FA aktifse Personal Access Token kullanmanız gerekir
- Token oluşturmak için: GitHub → Settings → Developer settings → Personal access tokens → Tokens (classic)

## Sorun Çıkarsa

### Remote zaten varsa:
```bash
git remote set-url origin https://github.com/ElifUcal/-Autonomous_Driving.git
```

### Force push (dikkatli kullanın):
```bash
git push -u origin main --force
```

