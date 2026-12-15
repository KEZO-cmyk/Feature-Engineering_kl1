# 🌿 Air Quality CO Prediction

Aplikasi prediksi kadar **CO (karbon monoksida)** di udara satu jam ke depan menggunakan **Random Forest Regressor**. Terdiri dari dua bagian:

- **Backend** — FastAPI, berjalan di lokal dan di-expose ke internet via ngrok
- **Frontend** — Flask, di-deploy ke Vercel

---

## Struktur Project

```
air-quality-app/
├── main.py               # FastAPI backend (API prediksi)
├── train_model.py        # Script training & simpan model
├── requirements.txt      # Dependency backend
├── AirQualityUCI.csv     # Dataset
├── model/
│   ├── co_prediction_model.pkl
│   └── metadata.json
└── client/               # Flask frontend
    ├── app.py
    ├── requirements.txt
    ├── vercel.json
    ├── templates/
    │   └── index.html
    └── static/
        ├── css/style.css
        └── js/app.js
```

---

## Prasyarat

- Python 3.10+
- [ngrok](https://ngrok.com/download) sudah terinstall dan sudah login (`ngrok config add-authtoken <token>`)

---

## 1. Setup Backend

### Install dependency

```bash
pip install -r requirements.txt
```

### Training model (jalankan sekali)

```bash
python train_model.py
```

Akan menghasilkan file `model/co_prediction_model.pkl` dan `model/metadata.json`.

### Jalankan FastAPI

```bash
uvicorn main:app --reload --port 8000
```

API berjalan di `http://localhost:8000`.
Dokumentasi interaktif tersedia di `http://localhost:8000/docs`.

---

## 2. Expose Backend via Ngrok

Buka terminal baru, jalankan:

```bash
ngrok http --domain=<your-static-domain>.ngrok-free.app 8000
```

> Ganti `<your-static-domain>` dengan static domain kamu dari [dashboard.ngrok.com](https://dashboard.ngrok.com) → **Domains**.

Kalau belum punya static domain, pakai:

```bash
ngrok http 8000
```

URL ngrok yang muncul (contoh: `https://xxxx.ngrok-free.app`) adalah alamat backend yang digunakan oleh frontend.

---

## 3. Setup Frontend (lokal)

```bash
cd client
pip install -r requirements.txt
```

Jalankan Flask:

```bash
python app.py
```

Frontend berjalan di `http://localhost:5000`.

> Pastikan URL ngrok di `client/app.py` pada variabel `BACKEND_URL` sudah sesuai, atau set via environment variable:
> ```bash
> BACKEND_URL=https://xxxx.ngrok-free.app python app.py
> ```

---

## 4. Deploy Frontend ke Vercel

Pastikan [Vercel CLI](https://vercel.com/docs/cli) sudah terinstall.

```bash
cd client
vercel login
vercel --prod
```

Setelah deploy, set environment variable `BACKEND_URL` di Vercel dashboard:
**Settings → Environment Variables → `BACKEND_URL` → `https://your-ngrok-url`**

---

## Endpoint API

| Method | Endpoint | Deskripsi |
|--------|----------|-----------|
| `GET` | `/` | Info API |
| `GET` | `/health` | Status server |
| `GET` | `/model-info` | Detail model & threshold |
| `POST` | `/predict` | Prediksi CO + label kualitas udara |

### Contoh Request `/predict`

```json
{
  "CO_lag_1": 2.1,
  "CO_lag_2": 1.9,
  "CO_rolling_3": 2.0,
  "PT08_S1_CO": 1050,
  "C6H6": 9.5,
  "NOx": 166,
  "NO2": 113,
  "T": 18.5,
  "RH": 47.7,
  "AH": 0.76
}
```

### Contoh Response

```json
{
  "predicted_co": 2.2273,
  "unit": "mg/m³",
  "status": {
    "level": "BAIK",
    "color": "green",
    "hex": "#00C853",
    "description": "Kualitas udara baik. Tidak ada risiko kesehatan.",
    "recommendation": "Aktivitas luar ruangan aman dilakukan."
  }
}
```

---

## Threshold Kualitas Udara (WHO 2021)

| Konsentrasi CO | Level | Warna |
|----------------|-------|-------|
| < 4 mg/m³ | BAIK | 🟢 |
| 4 – 10 mg/m³ | SEDANG | 🟡 |
| 10 – 15 mg/m³ | TIDAK SEHAT BAGI SENSITIF | 🟠 |
| 15 – 30 mg/m³ | TIDAK SEHAT | 🔴 |
| 30 – 60 mg/m³ | SANGAT TIDAK SEHAT | 🟣 |
| > 60 mg/m³ | BERBAHAYA | ⚫ |

---

## Tim

| Peran | Nama |
|-------|------|
| Machine Learning | Afifah & Nisa |
| UI | Mir |
| Backend | Andre & Faza |
