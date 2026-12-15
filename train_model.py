import pandas as pd
import numpy as np
import joblib
import json
import os

from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ==========================================
# 1. MEMBACA DATASET
# ==========================================

print("Membaca dataset...")

df = pd.read_csv(
    "AirQualityUCI.csv",
    sep=";",
    decimal=","
)

df = df.dropna(axis=1, how="all")
df = df.dropna(subset=["Date"])

df["datetime"] = pd.to_datetime(
    df["Date"] + " " + df["Time"],
    format="%d/%m/%Y %H.%M.%S",
    errors="coerce"
)

df = df.dropna(subset=["datetime"])
df = df.sort_values("datetime").reset_index(drop=True)
df = df.replace(-200, np.nan).replace([np.inf, -np.inf], np.nan)

print(f"Dataset berhasil dibaca: {len(df)} baris")

# ==========================================
# 2. FEATURE ENGINEERING
# ==========================================

print("Menyiapkan fitur...")

data = df.copy()

data["CO_lag_1"]      = data["CO(GT)"].shift(1)
data["CO_lag_2"]      = data["CO(GT)"].shift(2)
data["CO_rolling_3"]  = data["CO(GT)"].rolling(window=3).mean()
data["Target_CO"]     = data["CO(GT)"].shift(-1)

FEATURES = [
    "CO_lag_1",
    "CO_lag_2",
    "CO_rolling_3",
    "PT08.S1(CO)",
    "C6H6(GT)",
    "NOx(GT)",
    "NO2(GT)",
    "T",
    "RH",
    "AH"
]

X = data[FEATURES]
y = data["Target_CO"]

valid = y.notna()
X = X.loc[valid]
y = y.loc[valid]

print(f"Jumlah sampel setelah preprocessing: {len(X)}")

# ==========================================
# 3. SPLIT DATA
# ==========================================

split_index = int(len(X) * 0.8)

X_train = X.iloc[:split_index]
X_test  = X.iloc[split_index:]
y_train = y.iloc[:split_index]
y_test  = y.iloc[split_index:]

print(f"Training: {len(X_train)} | Testing: {len(X_test)}")

# ==========================================
# 4. TRAINING MODEL
# ==========================================

print("Training model...")

model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("random_forest", RandomForestRegressor(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    ))
])

model.fit(X_train, y_train)

print("Training selesai.")

# ==========================================
# 5. EVALUASI MODEL
# ==========================================

y_pred = model.predict(X_test)

mae  = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2   = r2_score(y_test, y_pred)

metrics = {
    "mae":  round(mae, 4),
    "rmse": round(rmse, 4),
    "r2":   round(r2, 4),
    "train_size": len(X_train),
    "test_size":  len(X_test),
    "features":   FEATURES
}

print("\n=== Evaluasi Model ===")
print(f"MAE  : {mae:.4f}")
print(f"RMSE : {rmse:.4f}")
print(f"R²   : {r2:.4f}")

# ==========================================
# 6. SIMPAN MODEL DAN METADATA
# ==========================================

os.makedirs("model", exist_ok=True)

# Simpan model pipeline
model_path = "model/co_prediction_model.pkl"
joblib.dump(model, model_path)
print(f"\nModel disimpan ke: {model_path}")

# Simpan daftar fitur dan metadata evaluasi
metadata_path = "model/metadata.json"
with open(metadata_path, "w") as f:
    json.dump(metrics, f, indent=2)
print(f"Metadata disimpan ke: {metadata_path}")

print("\nProses selesai!")
