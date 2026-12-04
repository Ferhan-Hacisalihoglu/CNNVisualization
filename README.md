# Neural Canvas

Quick, Draw! çizimlerini eğitilmiş iki modele gönderen React, TypeScript, Tailwind CSS ve FastAPI uygulaması.

## Modeller

- **Model 01 — Sınıflandırıcı:** Tek çizimi 20 şekilden biri olarak tahmin eder ve ağ aktivasyonlarını gösterir.
- **Model 02 — Benzerlik modeli:** Kullanıcının çizdiği iki şekli karşılaştırır; benzerlik sonucunu, CNN katmanlarının aktivasyonlarını ve 32 boyutlu vektörleri gösterir.

Model ağırlıkları `train/cnn_01.pth` ve `train/cnn_02.pth` dosyalarındadır. Sınıf adları ve eğitim verisi `train/data.npz` dosyasından yüklenir.

## Çalıştırma

Windows'ta `run.bat` dosyasını çalıştırarak backend ve frontend'i başlatın.

Elle başlatmak için önce proje kökünde Python bağımlılıklarını kurup API'yi çalıştırın:

```powershell
python -m pip install -r requirements.txt
uvicorn backend.main:app --reload
```

Başka bir terminalde frontend'i başlatın:

```powershell
cd frontend
npm install
npm run dev
```

Arayüz `http://localhost:5173`, API ise `http://localhost:8000` adresindedir. API adresini `VITE_API_URL` ortam değişkeniyle değiştirebilirsiniz.

## Ekran Görüntüleri
