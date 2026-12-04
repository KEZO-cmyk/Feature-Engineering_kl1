# Sistem Prediksi Kualitas Udara — Kadar CO

Flask + Random Forest (UCI AirQuality) dengan UI bergaya Windy. Tim: ML Afifah & Nisa · UI Mir · Backend Andre & Faza.

## Jalankan lokal
    python -m venv venv && source venv/bin/activate    # Windows: venv\Scripts\activate
    pip install -r requirements.txt
    python app.py                                      # http://localhost:5000
Letakkan `AirQualityUCI.csv` di root folder. Python 3.9–3.12 (pin numpy 1.26.4 tidak ter-install di 3.13).

## Mode statis
Buka `templates/index.html` langsung (butuh internet untuk CDN). Prediksi dinonaktifkan, data contoh dipakai.

## Tes
    python -m unittest discover -s tests -v
Memakai CSV sintetis berformat UCI (`tests/make_fake_csv.py`); tidak butuh dataset asli.
Env opsional: `AIRQ_CSV`, `AIRQ_MODEL`, `PORT`.

## Preflight deploy
- [ ] `python -m unittest discover -s tests` hijau
- [ ] `AirQualityUCI.csv` ikut ter-commit (tidak ada di `.gitignore`)
- [ ] `python app.py` mencetak `[INIT] Dataset siap` dan `[INIT] Model siap`
- [ ] Python 3.11 di host (`runtime.txt` / env `PYTHON_VERSION=3.11.9` di Render)
- [ ] Start command: `gunicorn app:app` (Procfile); health check: `/healthz`
- [ ] Tidak ada secret di repo; `.env` dan `model.joblib` di `.gitignore`
- [ ] Setelah live: buka URL, pilih waktu, Prediksi, Prev/Next, buka Grafik, cek di HP

## Deploy
- **Render**: New Web Service dari GitHub → build `pip install -r requirements.txt` → start `gunicorn app:app` → Health Check Path `/healthz`.
- **Railway**: hubungkan repo, Procfile terbaca otomatis.
- **PythonAnywhere**: upload, buat virtualenv, WSGI `from app import app as application`.
Model dilatih saat boot pertama (beberapa detik) lalu disimpan ke `model.joblib` bila filesystem bisa ditulis.
