"""
core.py
Logika bersama untuk Streamlit dan Flask:
- memuat model (Random Forest + K-Means)
- prediksi probabilitas membeli
- alasan prediksi per sesi (kontribusi fitur, metode Saabas untuk Random Forest)
- persona pengunjung (K-Means)
- rekomendasi aksi marketing
- kurva what-if untuk satu fitur
"""
import json
import os

import joblib
import numpy as np
import pandas as pd

from validation import InputValidationError, check_batch_columns, validate_frame

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "model")

NUMERIC = [
    "Administrative", "Administrative_Duration",
    "Informational", "Informational_Duration",
    "ProductRelated", "ProductRelated_Duration",
    "BounceRates", "ExitRates", "PageValues", "SpecialDay",
]
CATEGORICAL = [
    "Month", "VisitorType", "Weekend",
    "OperatingSystems", "Browser", "Region", "TrafficType",
]
FEATURES = NUMERIC + CATEGORICAL

# Fitur perilaku untuk clustering (tanpa kalender & kode teknis)
CLUSTER_FEATURES = [
    "Administrative", "Administrative_Duration",
    "Informational", "Informational_Duration",
    "ProductRelated", "ProductRelated_Duration",
    "BounceRates", "ExitRates", "PageValues",
]
NO_LOG = {"BounceRates", "ExitRates"}

LABELS = {
    "Administrative": "Halaman akun/administrasi",
    "Administrative_Duration": "Durasi di halaman akun",
    "Informational": "Halaman informasi",
    "Informational_Duration": "Durasi di halaman informasi",
    "ProductRelated": "Halaman produk",
    "ProductRelated_Duration": "Durasi di halaman produk",
    "BounceRates": "Bounce rate",
    "ExitRates": "Exit rate",
    "PageValues": "Page value",
    "SpecialDay": "Kedekatan hari spesial",
    "Month": "Bulan",
    "VisitorType": "Tipe pengunjung",
    "Weekend": "Akhir pekan",
    "OperatingSystems": "Kode sistem operasi",
    "Browser": "Kode browser",
    "Region": "Kode region",
    "TrafficType": "Kode sumber trafik",
}

# Contoh sesi ASLI dari online_shoppers_intention.csv (nomor baris data, mulai dari 1, tanpa header)
EXAMPLES = {
    "Membeli (baris 199)": {
        "Administrative": 0, "Administrative_Duration": 0.0, "Informational": 0, "Informational_Duration": 0.0,
        "ProductRelated": 17, "ProductRelated_Duration": 840.233333, "BounceRates": 0.0, "ExitRates": 0.001667,
        "PageValues": 109.176, "SpecialDay": 0.0, "Month": 'Mar', "VisitorType": 'New_Visitor',
        "Weekend": 'False', "OperatingSystems": '2', "Browser": '2', "Region": '9',
        "TrafficType": '2',
    },
    "Riset, tidak membeli (baris 5824)": {
        "Administrative": 4, "Administrative_Duration": 96.8, "Informational": 1, "Informational_Duration": 535.0,
        "ProductRelated": 9, "ProductRelated_Duration": 1888.2, "BounceRates": 0.0, "ExitRates": 0.027273,
        "PageValues": 0.0, "SpecialDay": 0.0, "Month": 'Nov', "VisitorType": 'Returning_Visitor',
        "Weekend": 'False', "OperatingSystems": '2', "Browser": '2', "Region": '9',
        "TrafficType": '2',
    },
    "Langsung keluar (baris 1)": {
        "Administrative": 0, "Administrative_Duration": 0.0, "Informational": 0, "Informational_Duration": 0.0,
        "ProductRelated": 1, "ProductRelated_Duration": 0.0, "BounceRates": 0.2, "ExitRates": 0.2,
        "PageValues": 0.0, "SpecialDay": 0.0, "Month": 'Feb', "VisitorType": 'Returning_Visitor',
        "Weekend": 'False', "OperatingSystems": '1', "Browser": '1', "Region": '1',
        "TrafficType": '1',
    },
}
DEFAULT_EXAMPLE = "Riset, tidak membeli (baris 5824)"


# ---------------------------------------------------------------- persona
def persona_matrix(df: pd.DataFrame) -> np.ndarray:
    """Transformasi log1p untuk fitur hitungan/durasi yang sangat miring."""
    X = df[CLUSTER_FEATURES].astype(float).copy()
    for c in CLUSTER_FEATURES:
        if c not in NO_LOG:
            X[c] = np.log1p(X[c].clip(lower=0))
    return X.values


# Aturan rekomendasi: persona x tingkat probabilitas
ACTIONS = {
    "Langsung Pergi": {
        "high": "Jarang terjadi untuk persona ini. Cek apakah halaman tujuan langsung ke checkout.",
        "mid": "Perbaiki halaman pendaratan: produk relevan di layar pertama, muat lebih cepat.",
        "low": "Jangan habiskan anggaran promo. Evaluasi iklan atau kata kunci yang membawa pengunjung ini.",
    },
    "Lihat Sekilas": {
        "high": "Tampilkan pengingat keranjang dan ongkir gratis agar tidak batal di langkah akhir.",
        "mid": "Tampilkan rekomendasi produk serupa dan ulasan pembeli untuk memperpanjang sesi.",
        "low": "Cukup ajak berlangganan notifikasi atau newsletter. Promo besar belum layak.",
    },
    "Cek Akun & Produk": {
        "high": "Pelanggan terdaftar yang hampir membeli: pastikan alur checkout satu klik berjalan.",
        "mid": "Kirim voucher personal ke akunnya berdasarkan produk yang terakhir dilihat.",
        "low": "Masukkan ke kampanye email berkala. Tidak perlu intervensi saat sesi berlangsung.",
    },
    "Riset Mendalam": {
        "high": "Bantu memutuskan: perbandingan produk, garansi, dan kontak CS di halaman produk.",
        "mid": "Kandidat terbaik untuk voucher terbatas waktu. Mereka sudah tertarik tapi masih menimbang.",
        "low": "Tawarkan simpan ke wishlist dan kirim pemberitahuan saat harga turun.",
    },
    "Siap Checkout": {
        "high": "Jangan diganggu pop-up promo. Pastikan pembayaran lancar dan kirim pengingat jika keranjang ditinggal.",
        "mid": "Kirim pengingat keranjang dalam 1 jam. Diskon kecil cukup bila belum checkout.",
        "low": "Tidak biasa untuk persona ini. Periksa apakah ada kendala teknis di halaman pembayaran.",
    },
}


class Engine:
    def __init__(self, model_dir=MODEL_DIR):
        self.rf = joblib.load(os.path.join(model_dir, "rf_purchase_model.joblib"))
        km = joblib.load(os.path.join(model_dir, "kmeans_persona.joblib"))
        self.scaler, self.kmeans = km["scaler"], km["kmeans"]
        with open(os.path.join(model_dir, "model_info.json")) as f:
            self.info = json.load(f)
        self.threshold = self.info["threshold"]
        self.options = self.info["category_options"]
        self.personas = {int(k): v for k, v in self.info["personas"].items()}
        self.quantiles = self.info["feature_quantiles"]

        pre = self.rf.named_steps["preprocess"]
        names = pre.get_feature_names_out()
        self._owner = []
        for n in names:
            raw = n.split("__", 1)[1]
            self._owner.append(next((c for c in CATEGORICAL if raw.startswith(c + "_")), raw))
        self._owner = np.array(self._owner)

    # ---------- input
    def frame(self, data) -> pd.DataFrame:
        """Ubah dict / DataFrame mentah menjadi DataFrame bertipe benar."""
        return validate_frame(data, numeric=NUMERIC, categorical=CATEGORICAL, options=self.options)

    # ---------- supervised
    def proba(self, df: pd.DataFrame) -> np.ndarray:
        return self.rf.predict_proba(df[FEATURES])[:, 1]

    def explain(self, df_one: pd.DataFrame) -> pd.DataFrame:
        """Kontribusi tiap fitur terhadap probabilitas (Saabas / tree interpreter).
        bias + jumlah kontribusi = probabilitas model."""
        Xt = self.rf.named_steps["preprocess"].transform(df_one[FEATURES])
        Xt = Xt.toarray() if hasattr(Xt, "toarray") else np.asarray(Xt)
        Xt = Xt.astype(np.float32)
        forest = self.rf.named_steps["model"]
        contrib = np.zeros(Xt.shape[1])
        bias = 0.0
        for est in forest.estimators_:
            t = est.tree_
            val = t.value[:, 0, :]
            val = val[:, 1] / val.sum(axis=1)
            node = 0
            bias += val[0]
            while t.children_left[node] != -1:
                f = t.feature[node]
                nxt = (t.children_left[node] if Xt[0, f] <= t.threshold[node]
                       else t.children_right[node])
                contrib[f] += val[nxt] - val[node]
                node = nxt
        n = len(forest.estimators_)
        contrib /= n
        out = (pd.DataFrame({"feature": self._owner, "contribution": contrib})
               .groupby("feature", as_index=False)["contribution"].sum())
        out["label"] = out["feature"].map(LABELS)
        out["value"] = out["feature"].map(lambda c: df_one.iloc[0][c])
        out.attrs["bias"] = bias / n
        return out.sort_values("contribution", key=np.abs, ascending=False).reset_index(drop=True)

    def sensitivity(self, df_one: pd.DataFrame, feature: str, points=40) -> pd.DataFrame:
        lo, hi = self.quantiles[feature]["min"], self.quantiles[feature]["p99"]
        cur = float(df_one.iloc[0][feature])
        grid = np.unique(np.concatenate([np.linspace(lo, max(hi, cur), points), [cur]]))
        if feature in ("Administrative", "Informational", "ProductRelated"):
            grid = np.unique(np.round(grid))
        rows = pd.concat([df_one] * len(grid), ignore_index=True)
        rows[feature] = grid
        return pd.DataFrame({feature: grid, "Probabilitas": self.proba(rows)})

    # ---------- unsupervised
    def persona_id(self, df: pd.DataFrame) -> np.ndarray:
        return self.kmeans.predict(self.scaler.transform(persona_matrix(df)))

    def persona(self, df_one: pd.DataFrame) -> dict:
        return self.personas[int(self.persona_id(df_one)[0])]

    # ---------- gabungan
    def band(self, p: float) -> str:
        if p >= self.threshold:
            return "high"
        return "mid" if p >= 0.15 else "low"

    def action(self, persona_name: str, p: float) -> str:
        return ACTIONS[persona_name][self.band(p)]

    def analyze(self, data) -> dict:
        df = self.frame(data)
        if len(df) != 1:
            raise InputValidationError("Analisis sesi hanya menerima satu baris; gunakan prediksi batch.")
        p = float(self.proba(df)[0])
        per = self.persona(df)
        exp = self.explain(df)
        return {
            "row": df.iloc[0].to_dict(),
            "probability": p,
            "label": int(p >= self.threshold),
            "band": self.band(p),
            "persona": per,
            "action": self.action(per["name"], p),
            "explanation": exp,
            "base_rate": exp.attrs["bias"],
        }

    def batch(self, df_raw: pd.DataFrame) -> pd.DataFrame:
        check_batch_columns(df_raw)
        df = self.frame(df_raw)
        p = self.proba(df)
        pid = self.persona_id(df)
        out = df_raw.copy()
        out.insert(0, "Probabilitas", p)
        out.insert(1, "Prediksi", np.where(p >= self.threshold, "Membeli", "Tidak membeli"))
        names = [self.personas[int(i)]["name"] for i in pid]
        out.insert(2, "Persona", names)
        out.insert(3, "Aksi", [self.action(n, q) for n, q in zip(names, p)])
        return out


def fmt_value(feature, value):
    if feature in ("Administrative_Duration", "Informational_Duration", "ProductRelated_Duration"):
        v = float(value)
        return f"{v/60:.1f} menit" if v >= 60 else f"{v:.0f} detik"
    if feature in ("BounceRates", "ExitRates"):
        return f"{float(value):.3f}"
    if feature == "PageValues":
        return f"{float(value):.2f}"
    if feature in ("Administrative", "Informational", "ProductRelated"):
        return f"{int(float(value))} halaman"
    if feature == "Weekend":
        return "Ya" if str(value) == "True" else "Tidak"
    return str(value)
