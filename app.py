import streamlit as st
import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ==========================================
# 1. PENGATURAN APLIKASI
# ==========================================

st.set_page_config(
    page_title="Air Quality Prediction",
    page_icon="🌿",
    layout="wide"
)

st.title("🌿 Air Quality Prediction")

st.write(
    "Prediksi kadar CO udara berdasarkan data pengukuran "
    "dan kondisi udara sebelumnya."
)

# ==========================================
# 2. MEMBACA DATASET
# ==========================================

@st.cache_data
def load_data():

    df = pd.read_csv(
        "AirQualityUCI.csv",
        sep=";",
        decimal=","
    )

    # Menghapus kolom kosong
    df = df.dropna(axis=1, how="all")

    # Menghapus baris tanpa tanggal
    df = df.dropna(subset=["Date"])

    # Mengubah tanggal dan waktu menjadi datetime
    df["datetime"] = pd.to_datetime(
        df["Date"] + " " + df["Time"],
        format="%d/%m/%Y %H.%M.%S",
        errors="coerce"
    )

    # Menghapus tanggal yang tidak valid
    df = df.dropna(subset=["datetime"])

    # Mengurutkan data berdasarkan waktu
    df = df.sort_values("datetime")
    df = df.reset_index(drop=True)

    # Mengubah -200 menjadi missing value
    df = df.replace(-200, np.nan)

    # Mengubah nilai tak hingga menjadi missing value
    df = df.replace(
        [np.inf, -np.inf],
        np.nan
    )

    return df


# ==========================================
# 3. PREPROCESSING DAN FEATURE ENGINEERING
# ==========================================

def prepare_data(df):

    data = df.copy()

    # Fitur CO dari pengukuran sebelumnya
    data["CO_lag_1"] = data["CO(GT)"].shift(1)

    data["CO_lag_2"] = data["CO(GT)"].shift(2)

    # Rata-rata CO selama 3 pengukuran terakhir
    data["CO_rolling_3"] = (
        data["CO(GT)"]
        .rolling(window=3)
        .mean()
    )

    # Target CO satu jam berikutnya
    data["Target_CO"] = data["CO(GT)"].shift(-1)

    # Fitur yang digunakan untuk model
    features = [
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

    # Data input dan target
    X = data[features]
    y = data["Target_CO"]

    # Menghapus baris yang targetnya kosong
    valid = y.notna()

    X = X.loc[valid]
    y = y.loc[valid]

    return X, y, features


# ==========================================
# 4. MEMBACA DATASET SECARA OTOMATIS
# ==========================================

try:

    # Dataset langsung dibaca dari folder project
    df = load_data()

    X, y, features = prepare_data(df)

    st.success("Dataset berhasil dibaca!")

    # ==========================================
    # 5. INFORMASI DATASET
    # ==========================================

    st.subheader("Informasi Dataset")

    col1, col2, col3 = st.columns(3)

    col1.metric("Jumlah Data", f"{len(df):,}")
    col2.metric("Jumlah Fitur", len(features))
    col3.metric(
        "Jumlah Missing Value",
        int(X.isna().sum().sum())
    )

    # ==========================================
    # 6. MEMBAGI DATA TRAINING DAN TESTING
    # ==========================================

    split_index = int(len(X) * 0.8)

    X_train = X.iloc[:split_index]
    X_test = X.iloc[split_index:]

    y_train = y.iloc[:split_index]
    y_test = y.iloc[split_index:]

    # ==========================================
    # 7. MEMBUAT MODEL MACHINE LEARNING
    # ==========================================

    model = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="median")
        ),
        (
            "random_forest",
            RandomForestRegressor(
                n_estimators=100,
                random_state=42,
                n_jobs=-1
            )
        )
    ])

    model.fit(X_train, y_train)

    # ==========================================
    # 8. EVALUASI MODEL
    # ==========================================

    y_pred = model.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)

    rmse = np.sqrt(
        mean_squared_error(y_test, y_pred)
    )

    r2 = r2_score(y_test, y_pred)

    st.subheader("Evaluasi Model")

    col1, col2, col3 = st.columns(3)

    col1.metric("MAE", f"{mae:.3f}")
    col2.metric("RMSE", f"{rmse:.3f}")
    col3.metric("R²", f"{r2:.3f}")

    # ==========================================
    # 9. MEMILIH WAKTU PENGUKURAN
    # ==========================================

    st.divider()

    st.subheader("Prediksi Kadar CO")

    st.write(
        "Pilih waktu pengukuran yang tersedia pada dataset. "
        "Website akan mengambil data kondisi udara secara otomatis."
    )

    waktu_pengukuran = X.index.tolist()

    selected_index = st.selectbox(
        "Pilih waktu pengukuran",
        options=waktu_pengukuran,
        format_func=lambda idx: df.loc[idx, "datetime"].strftime(
            "%d-%m-%Y %H:%M"
        )
    )

    data_terpilih = X.loc[[selected_index]]

    waktu_terpilih = df.loc[selected_index, "datetime"]

    st.info(
        f"Data pengukuran yang dipilih: "
        f"{waktu_terpilih.strftime('%d-%m-%Y pukul %H:%M')}"
    )

    # ==========================================
    # 10. MENAMPILKAN KONDISI UDARA
    # ==========================================

    st.subheader("Kondisi Udara pada Waktu Terpilih")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "CO Sebelumnya",
        f"{data_terpilih['CO_lag_1'].iloc[0]:.2f} mg/m³"
    )

    col2.metric(
        "Suhu",
        f"{data_terpilih['T'].iloc[0]:.2f} °C"
    )

    col3.metric(
        "Kelembapan Relatif",
        f"{data_terpilih['RH'].iloc[0]:.2f} %"
    )

    # ==========================================
    # 11. MELAKUKAN PREDIKSI
    # ==========================================

    if st.button("Prediksi Kadar CO", type="primary"):

        hasil = model.predict(data_terpilih)[0]

        st.success("Prediksi berhasil dilakukan!")

        st.metric(
            "Perkiraan Kadar CO Pengukuran Berikutnya",
            f"{hasil:.2f} mg/m³"
        )

        st.info(
            "Hasil merupakan perkiraan dari model machine learning, "
            "bukan pengukuran langsung."
        )

        posisi = X.index.get_loc(selected_index)

        if posisi + 1 < len(X):

            index_berikutnya = X.index[posisi + 1]

            waktu_berikutnya = df.loc[
                index_berikutnya,
                "datetime"
            ]

            st.write(
                "Waktu pengukuran berikutnya dalam dataset: "
                f"{waktu_berikutnya.strftime('%d-%m-%Y %H:%M')}"
            )

    # ==========================================
    # 12. GRAFIK PREDIKSI DAN DATA AKTUAL
    # ==========================================

    st.divider()

    st.subheader("Grafik Prediksi dan Data Aktual")

    jumlah_data = min(100, len(y_test))

    grafik = pd.DataFrame({
        "Aktual": y_test.iloc[:jumlah_data].values,
        "Prediksi": y_pred[:jumlah_data]
    })

    st.line_chart(grafik)

except FileNotFoundError:

    st.error(
        "Dataset AirQualityUCI.csv tidak ditemukan. "
        "Pastikan file CSV berada di folder yang sama "
        "dengan app.py."
    )

except Exception as e:

    st.error(
        f"Terjadi kesalahan saat menjalankan aplikasi: {e}"
    )