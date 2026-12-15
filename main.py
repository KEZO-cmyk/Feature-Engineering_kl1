import joblib
import json
import numpy as np

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# ==========================================
# INISIALISASI APLIKASI
# ==========================================

app = FastAPI(
    title="Air Quality CO Prediction API",
    description=(
        "API prediksi konsentrasi CO (karbon monoksida) satu jam ke depan "
        "berdasarkan 10 variabel kondisi udara. "
        "Output berupa nilai CO (mg/m³) beserta label kualitas udara "
        "sesuai standar WHO."
    ),
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"]
)

# ==========================================
# LOAD MODEL
# ==========================================

try:
    model = joblib.load("model/co_prediction_model.pkl")
    with open("model/metadata.json") as f:
        metadata = json.load(f)
except FileNotFoundError:
    raise RuntimeError(
        "Model tidak ditemukan. Jalankan train_model.py terlebih dahulu."
    )

# ==========================================
# THRESHOLD & LABEL KUALITAS UDARA CO
# Referensi: WHO Air Quality Guidelines 2021
# Satuan: mg/m³
#
# < 4       → BAIK       (hijau)
# 4 – 10    → SEDANG     (kuning)
# 10 – 15   → TIDAK SEHAT SENSITIF (oranye)
# 15 – 30   → TIDAK SEHAT (merah)
# 30 – 60   → SANGAT TIDAK SEHAT (ungu)
# > 60      → BERBAHAYA  (hitam)
# ==========================================

def get_co_status(co: float) -> dict:
    if co < 4.0:
        return {
            "level": "BAIK",
            "color": "green",
            "hex": "#00C853",
            "description": "Kualitas udara baik. Tidak ada risiko kesehatan.",
            "recommendation": "Aktivitas luar ruangan aman dilakukan."
        }
    elif co < 10.0:
        return {
            "level": "SEDANG",
            "color": "yellow",
            "hex": "#FFD600",
            "description": "Kualitas udara sedang. Konsentrasi CO mulai meningkat.",
            "recommendation": "Kelompok sensitif (anak-anak, lansia, penderita asma) sebaiknya mengurangi aktivitas luar ruangan."
        }
    elif co < 15.0:
        return {
            "level": "TIDAK SEHAT BAGI SENSITIF",
            "color": "orange",
            "hex": "#FF6D00",
            "description": "Konsentrasi CO melewati 10 mg/m³ (batas WHO 8 jam).",
            "recommendation": "Kelompok sensitif hindari paparan langsung. Masyarakat umum kurangi aktivitas fisik berat di luar ruangan."
        }
    elif co < 30.0:
        return {
            "level": "TIDAK SEHAT",
            "color": "red",
            "hex": "#D50000",
            "description": "Konsentrasi CO berbahaya bagi semua orang.",
            "recommendation": "Semua orang hindari aktivitas luar ruangan. Pertimbangkan pembatasan lalu lintas di jalur ini."
        }
    elif co < 60.0:
        return {
            "level": "SANGAT TIDAK SEHAT",
            "color": "purple",
            "hex": "#6A1B9A",
            "description": "Konsentrasi CO sangat tinggi. Risiko kesehatan serius.",
            "recommendation": "Tutup jalur atau area terdampak. Warga dievakuasi dari zona paparan."
        }
    else:
        return {
            "level": "BERBAHAYA",
            "color": "black",
            "hex": "#212121",
            "description": "Konsentrasi CO ekstrem. Kondisi darurat kesehatan.",
            "recommendation": "Segera evakuasi area. Hubungi otoritas kesehatan dan lingkungan setempat."
        }

# ==========================================
# SCHEMA INPUT
# 10 variabel X sesuai fitur model
# ==========================================

class PredictionInput(BaseModel):
    # --- Fitur rekayasa berbasis historis CO ---
    CO_lag_1: float = Field(
        ...,
        description="Nilai CO 1 jam sebelumnya (mg/m³)",
        example=2.1
    )
    CO_lag_2: float = Field(
        ...,
        description="Nilai CO 2 jam sebelumnya (mg/m³)",
        example=1.9
    )
    CO_rolling_3: float = Field(
        ...,
        description="Rata-rata CO 3 jam terakhir (mg/m³)",
        example=2.0
    )
    # --- Fitur sensor dan kondisi udara ---
    PT08_S1_CO: float = Field(
        ...,
        description="Respons sensor tungsten oksida (PT08.S1) untuk CO",
        example=1050.0
    )
    C6H6: float = Field(
        ...,
        description="Konsentrasi benzena — C6H6(GT) (mg/m³)",
        example=9.5
    )
    NOx: float = Field(
        ...,
        description="Konsentrasi nitrogen oksida — NOx(GT) (ppb)",
        example=166.0
    )
    NO2: float = Field(
        ...,
        description="Konsentrasi nitrogen dioksida — NO2(GT) (µg/m³)",
        example=113.0
    )
    T: float = Field(
        ...,
        description="Suhu udara (°C)",
        example=18.5
    )
    RH: float = Field(
        ...,
        description="Kelembapan relatif (%)",
        example=47.7
    )
    AH: float = Field(
        ...,
        description="Kelembapan absolut",
        example=0.76
    )

    class Config:
        json_schema_extra = {
            "example": {
                "CO_lag_1": 2.1,
                "CO_lag_2": 1.9,
                "CO_rolling_3": 2.0,
                "PT08_S1_CO": 1050.0,
                "C6H6": 9.5,
                "NOx": 166.0,
                "NO2": 113.0,
                "T": 18.5,
                "RH": 47.7,
                "AH": 0.76
            }
        }

# ==========================================
# SCHEMA OUTPUT
# ==========================================

class COStatus(BaseModel):
    level: str
    color: str
    hex: str
    description: str
    recommendation: str

class PredictionOutput(BaseModel):
    predicted_co: float
    unit: str
    status: COStatus

# ==========================================
# ENDPOINTS
# ==========================================

@app.get("/", tags=["Info"])
def root():
    return {
        "name": "Air Quality CO Prediction API",
        "version": "1.0.0",
        "docs": "/docs",
        "endpoints": {
            "POST /predict": "Prediksi CO + label kualitas udara",
            "GET /model-info": "Info model dan evaluasi",
            "GET /health": "Status server"
        }
    }


@app.get("/health", tags=["Info"])
def health():
    return {"status": "ok", "model_loaded": model is not None}


@app.get("/model-info", tags=["Info"])
def model_info():
    return {
        "algorithm": "Random Forest Regressor",
        "task": "Regresi — prediksi konsentrasi CO (mg/m³) satu jam ke depan",
        "input_features": [
            {"name": "CO_lag_1",    "description": "CO 1 jam sebelumnya (mg/m³)"},
            {"name": "CO_lag_2",    "description": "CO 2 jam sebelumnya (mg/m³)"},
            {"name": "CO_rolling_3","description": "Rata-rata CO 3 jam terakhir (mg/m³)"},
            {"name": "PT08_S1_CO",  "description": "Sensor tungsten oksida PT08.S1"},
            {"name": "C6H6",        "description": "Benzena (mg/m³)"},
            {"name": "NOx",         "description": "Nitrogen oksida (ppb)"},
            {"name": "NO2",         "description": "Nitrogen dioksida (µg/m³)"},
            {"name": "T",           "description": "Suhu udara (°C)"},
            {"name": "RH",          "description": "Kelembapan relatif (%)"},
            {"name": "AH",          "description": "Kelembapan absolut"}
        ],
        "output": "predicted_co (mg/m³) + status kualitas udara",
        "evaluation": {
            "MAE":  metadata["mae"],
            "RMSE": metadata["rmse"],
            "R2":   metadata["r2"]
        },
        "threshold_reference": "WHO Air Quality Guidelines 2021",
        "thresholds": [
            {"range": "< 4 mg/m³",    "level": "BAIK",                       "color": "green"},
            {"range": "4–10 mg/m³",   "level": "SEDANG",                     "color": "yellow"},
            {"range": "10–15 mg/m³",  "level": "TIDAK SEHAT BAGI SENSITIF",  "color": "orange"},
            {"range": "15–30 mg/m³",  "level": "TIDAK SEHAT",                "color": "red"},
            {"range": "30–60 mg/m³",  "level": "SANGAT TIDAK SEHAT",         "color": "purple"},
            {"range": "> 60 mg/m³",   "level": "BERBAHAYA",                  "color": "black"}
        ]
    }


@app.post("/predict", response_model=PredictionOutput, tags=["Prediction"])
def predict(payload: PredictionInput):
    """
    Masukkan 10 variabel kondisi udara, endpoint akan mengembalikan:
    - `predicted_co` : prediksi konsentrasi CO satu jam ke depan (mg/m³)
    - `status`       : label kualitas udara (BAIK / SEDANG / TIDAK SEHAT / dst)
    """
    try:
        # Susun fitur dalam urutan dan nama kolom yang sama persis saat training
        import pandas as pd
        features = pd.DataFrame([{
            "CO_lag_1":     payload.CO_lag_1,
            "CO_lag_2":     payload.CO_lag_2,
            "CO_rolling_3": payload.CO_rolling_3,
            "PT08.S1(CO)":  payload.PT08_S1_CO,
            "C6H6(GT)":     payload.C6H6,
            "NOx(GT)":      payload.NOx,
            "NO2(GT)":      payload.NO2,
            "T":            payload.T,
            "RH":           payload.RH,
            "AH":           payload.AH
        }])

        predicted_co = round(float(model.predict(features)[0]), 4)
        status = get_co_status(predicted_co)

        return PredictionOutput(
            predicted_co=predicted_co,
            unit="mg/m³",
            status=COStatus(**status)
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
