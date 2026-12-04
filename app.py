import os
import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.environ.get("AIRQ_CSV", os.path.join(BASE_DIR, "AirQualityUCI.csv"))
MODEL_PATH = os.environ.get("AIRQ_MODEL", os.path.join(BASE_DIR, "model.joblib"))

# Kontrak ML (final): urutan fitur tidak boleh diubah
FEATURES = [
    "CO_lag_1", "CO_lag_2", "CO_rolling_3",
    "PT08.S1(CO)", "C6H6(GT)", "NOx(GT)", "NO2(GT)",
    "T", "RH", "AH",
]

app = Flask(__name__)


def fmt_dt(ts):
    return ts.strftime("%d-%m-%Y %H:%M")


def fmt_num(v):
    return "-" if pd.isna(v) else f"{float(v):.2f}"


def load_and_prepare_data():
    df = pd.read_csv(CSV_PATH, sep=";", decimal=",")
    df = df.loc[:, ~df.columns.str.contains("^Unnamed")]
    df = df.replace([-200, np.inf, -np.inf], np.nan)
    df = df.dropna(subset=["Date", "Time"])
    df["DateTime"] = pd.to_datetime(
        df["Date"].astype(str) + " " + df["Time"].astype(str).str.replace(".", ":", regex=False),
        format="%d/%m/%Y %H:%M:%S", errors="coerce",
    )
    df = df.dropna(subset=["DateTime"]).sort_values("DateTime").reset_index(drop=True)

    df["CO_lag_1"] = df["CO(GT)"].shift(1)
    df["CO_lag_2"] = df["CO(GT)"].shift(2)
    df["CO_rolling_3"] = df["CO(GT)"].rolling(window=3).mean()
    df["Target_CO"] = df["CO(GT)"].shift(-1)

    return df.dropna(subset=FEATURES + ["Target_CO"]).reset_index(drop=True)


def train_pipeline(df, pipeline=None):
    split = int(len(df) * 0.8)  # temporal, tanpa shuffle
    train, test = df.iloc[:split], df.iloc[split:]
    X_test, y_test = test[FEATURES], test["Target_CO"]

    if pipeline is None:
        pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)),
        ])
        pipeline.fit(train[FEATURES], train["Target_CO"])

    y_pred = pipeline.predict(X_test)
    metrics = {
        "mae": round(float(mean_absolute_error(y_test, y_pred)), 4),
        "rmse": round(float(np.sqrt(mean_squared_error(y_test, y_pred))), 4),
        "r2": round(float(r2_score(y_test, y_pred)), 4),
    }
    chart_data = {
        "labels": test["DateTime"].iloc[:30].dt.strftime("%d-%m-%Y %H:%M").tolist(),
        "actual": [round(float(v), 3) for v in y_test.iloc[:30]],
        "pred": [round(float(v), 3) for v in y_pred[:30]],
    }
    return pipeline, metrics, chart_data


# ---------- Inisialisasi saat startup ----------
df = load_and_prepare_data()
print(f"[INIT] Dataset siap: {len(df)} baris valid")

_loaded = None
if os.path.exists(MODEL_PATH):
    try:
        _loaded = joblib.load(MODEL_PATH)
    except Exception as exc:
        print(f"[INIT] Gagal load model.joblib ({exc}), melatih ulang")
pipeline, metrics, chart_data = train_pipeline(df, _loaded)
if _loaded is None:
    try:
        joblib.dump(pipeline, MODEL_PATH)
    except OSError as exc:  # filesystem read-only di sebagian host
        print(f"[INIT] Model tidak disimpan ({exc})")
print(f"[INIT] Model siap. MAE={metrics['mae']} RMSE={metrics['rmse']} R2={metrics['r2']}")

_step = max(1, -(-len(df) // 500))  # ceil(n/500) -> maks 500 opsi
waktu_options = [{"index": int(i), "label": fmt_dt(df.at[i, "DateTime"])}
                 for i in range(0, len(df), _step)]


def base_context():
    return {
        "mae": metrics["mae"], "rmse": metrics["rmse"], "r2": metrics["r2"],
        "waktu_options": waktu_options,
        "chart_labels": chart_data["labels"],
        "actual_data": chart_data["actual"],
        "pred_data": chart_data["pred"],
        "selected_index": None, "prediction_text": None, "nilai_prediksi": None,
        "waktu_berikutnya": None, "co_sebelumnya": None, "suhu": None,
        "kelembapan": None, "error_message": None,
    }


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html", **base_context())


@app.route("/healthz", methods=["GET"])
def healthz():
    return jsonify(status="ok", rows=len(df))


def status_of(v):
    return "good" if v < 4.4 else ("warn" if v <= 9.4 else "bad")


STATUS_LABEL = {"good": "Baik", "warn": "Sedang", "bad": "Tidak Sehat"}


def compute_prediction(idx):
    if not 0 <= idx < len(df):
        raise ValueError(f"Indeks {idx} di luar rentang data (0–{len(df) - 1}).")
    row = df.iloc[idx]
    X_pred = pd.DataFrame([[row[f] for f in FEATURES]], columns=FEATURES)
    pred_value = round(max(float(pipeline.predict(X_pred)[0]), 0.0), 3)
    st = status_of(pred_value)
    return {
        "selected_index": idx,
        "prediction_text": f"{pred_value:.3f}",
        "nilai_prediksi": pred_value,
        "status": st,
        "status_label": STATUS_LABEL[st],
        "waktu_berikutnya": fmt_dt(row["DateTime"] + pd.Timedelta(hours=1)),
        "co_sebelumnya": fmt_num(row["CO_lag_1"]),
        "suhu": fmt_num(row["T"]),
        "kelembapan": fmt_num(row["RH"]),
    }


@app.route("/predict", methods=["POST"])
def predict():
    """Form biasa -> HTML (alur flowchart J-S). Accept: application/json -> JSON tanpa reload."""
    wants_json = request.accept_mimetypes.best == "application/json"
    ctx = base_context()
    try:
        raw = request.form.get("selected_index", "").strip()
        if not raw.lstrip("-").isdigit():
            raise ValueError("Pilih waktu pengukuran yang valid.")
        result = compute_prediction(int(raw))
    except Exception as exc:
        app.logger.warning("predict gagal: %s", exc)
        msg = f"Prediksi gagal: {exc}"
        if wants_json:
            return jsonify(error_message=msg), 400
        ctx["error_message"] = msg
        return render_template("index.html", **ctx)

    if wants_json:
        return jsonify(result)

    idx = result["selected_index"]
    opts = list(waktu_options)
    if all(o["index"] != idx for o in opts):
        opts.append({"index": idx, "label": fmt_dt(df.at[idx, "DateTime"])})
        opts.sort(key=lambda o: o["index"])
    ctx.update({k: result[k] for k in (
        "selected_index", "prediction_text", "nilai_prediksi", "waktu_berikutnya",
        "co_sebelumnya", "suhu", "kelembapan")})
    ctx["waktu_options"] = opts
    return render_template("index.html", **ctx)


@app.route("/api/forecast", methods=["GET"])
def forecast():
    """Prediksi berurutan untuk strip timeline (warna tiap jam)."""
    try:
        center = int(request.args.get("center", 0))
        count = min(max(int(request.args.get("count", 48)), 1), 120)
    except ValueError:
        return jsonify(error_message="Parameter tidak valid."), 400
    center = min(max(center, 0), len(df) - 1)
    end = min(len(df), max(center - 6, 0) + count)
    start = max(0, end - count)
    sub = df.iloc[start:end]
    preds = np.clip(pipeline.predict(sub[FEATURES]), 0.0, None)
    items = []
    for i, ts, p in zip(sub.index, sub["DateTime"], preds):
        p = round(float(p), 3)
        items.append({"index": int(i), "label": fmt_dt(ts), "pred": p, "status": status_of(p)})
    return jsonify(items=items)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)