import os, sys, tempfile, unittest
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_fake_csv import make_fake_csv

_tmp = tempfile.mkdtemp()
os.environ["AIRQ_CSV"] = os.path.join(_tmp, "fake.csv")
os.environ["AIRQ_MODEL"] = os.path.join(_tmp, "model.joblib")
make_fake_csv(os.environ["AIRQ_CSV"])
import app as air  # noqa: E402


class Stub:
    def __init__(self, v): self.v = v
    def predict(self, X): return np.array([self.v])


class DataContract(unittest.TestCase):
    def test_bersih_dan_terurut(self):
        d = air.df
        self.assertTrue(d["DateTime"].is_monotonic_increasing)
        self.assertFalse(d[air.FEATURES + ["Target_CO"]].isna().any().any())
        self.assertFalse((d.select_dtypes("number") == -200).any().any())
        self.assertFalse(any(c.startswith("Unnamed") for c in d.columns))

    def test_target_adalah_co_jam_berikutnya(self):
        d = air.df.set_index("DateTime")
        checked = 0
        for ts in d.index[:200]:
            nxt = ts + pd.Timedelta(hours=1)
            if nxt in d.index:
                self.assertEqual(d.at[ts, "Target_CO"], d.at[nxt, "CO(GT)"]); checked += 1
        self.assertGreater(checked, 50)

    def test_split_temporal_dan_chart(self):
        split = int(len(air.df) * 0.8)
        self.assertEqual(air.chart_data["labels"][0], air.df.at[split, "DateTime"].strftime("%d-%m-%Y %H:%M"))
        self.assertEqual(len(air.chart_data["actual"]), 30)

    def test_metrik_4_desimal(self):
        for k in ("mae", "rmse", "r2"):
            self.assertEqual(air.metrics[k], round(air.metrics[k], 4))


class Routes(unittest.TestCase):
    def setUp(self): self.c = air.app.test_client()

    def test_index(self):
        r = self.c.get("/"); html = r.get_data(as_text=True)
        self.assertEqual(r.status_code, 200)
        self.assertIn("Belum ada prediksi", html)
        self.assertNotIn('class="pred-block"', html)
        self.assertIn("../static/css/style.css", html)

    def test_healthz(self):
        self.assertEqual(self.c.get("/healthz").get_json()["status"], "ok")

    def test_predict_valid(self):
        html = self.c.post("/predict", data={"selected_index": "10"}).get_data(as_text=True)
        self.assertIn('class="pred-block"', html)
        self.assertIn("status-badge", html)
        self.assertIn('data-has-prediction="true"', html)
        self.assertNotIn('class="banner banner-error"', html)

    def test_predict_invalid(self):
        for bad in ("abc", "", "-1", "999999"):
            html = self.c.post("/predict", data={"selected_index": bad}).get_data(as_text=True)
            self.assertIn('class="banner banner-error"', html, bad)
            self.assertIn("Belum ada prediksi", html)

    def test_prediksi_tidak_negatif(self):
        orig = air.pipeline
        try:
            air.pipeline = Stub(-3.0)
            html = self.c.post("/predict", data={"selected_index": "10"}).get_data(as_text=True)
            self.assertIn("0.000", html)
        finally:
            air.pipeline = orig

    def test_ambang_status(self):
        orig = air.pipeline
        cases = [(0.5, "good", "Baik"), (4.399, "good", "Baik"), (4.4, "warn", "Sedang"),
                 (9.4, "warn", "Sedang"), (9.401, "bad", "Tidak Sehat"), (15, "bad", "Tidak Sehat")]
        try:
            for v, cls, label in cases:
                air.pipeline = Stub(v)
                html = self.c.post("/predict", data={"selected_index": "10"}).get_data(as_text=True)
                self.assertIn(f"status-badge {cls}", html, v)
                self.assertIn(label, html, v)
        finally:
            air.pipeline = orig

    def test_opsi_terpilih_selected(self):
        html = self.c.post("/predict", data={"selected_index": "7"}).get_data(as_text=True)
        self.assertRegex(html, r'<option value="7"\s+selected>')


if __name__ == "__main__":
    unittest.main()
