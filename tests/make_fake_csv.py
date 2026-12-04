"""Membuat CSV sintetis berformat UCI (sep=';', decimal=',') untuk pengujian."""
import numpy as np
import pandas as pd


def make_fake_csv(path, n=400, seed=0):
    rng = np.random.default_rng(seed)
    ts = pd.date_range("2004-03-10 18:00", periods=n, freq="h")
    co = np.clip(2 + 1.5 * np.sin(np.arange(n) / 8) + rng.normal(0, .3, n), 0.1, None)
    d = pd.DataFrame({
        "Date": ts.strftime("%d/%m/%Y"), "Time": ts.strftime("%H.%M.%S"),
        "CO(GT)": co.round(1), "PT08.S1(CO)": rng.normal(1100, 80, n).round(0),
        "NMHC(GT)": -200, "C6H6(GT)": rng.normal(10, 3, n).round(1),
        "PT08.S2(NMHC)": rng.normal(950, 90, n).round(0), "NOx(GT)": rng.normal(150, 40, n).round(0),
        "PT08.S3(NOx)": rng.normal(1000, 90, n).round(0), "NO2(GT)": rng.normal(100, 25, n).round(0),
        "PT08.S4(NO2)": rng.normal(1500, 120, n).round(0), "PT08.S5(O3)": rng.normal(1000, 150, n).round(0),
        "T": rng.normal(13, 4, n).round(1), "RH": rng.normal(48, 10, n).round(1),
        "AH": rng.normal(0.8, 0.2, n).round(4),
    })
    d.loc[[5, 50], "CO(GT)"] = -200      # nilai hilang khas UCI
    d.loc[[30], "T"] = -200
    d["Unnamed: 15"] = np.nan
    d["Unnamed: 16"] = np.nan
    d.to_csv(path, sep=";", decimal=",", index=False)
