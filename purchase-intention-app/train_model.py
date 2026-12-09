"""
train_model.py
Melatih dua model dari dataset Online Shoppers Purchasing Intention (UCI):

1. SUPERVISED  - Random Forest (model final UTS Kelompok 3)
   - hapus duplikat (12.330 -> 12.205 baris), stratified split 80:20, random_state=42
   - StandardScaler (numerik) + OneHotEncoder (nominal)
   - n_estimators=700, max_depth=8, min_samples_leaf=2, max_features=0.3
   - threshold 0.354 (dari OOF prediction data training)

2. UNSUPERVISED - K-Means untuk segmentasi persona pengunjung
   - 9 fitur perilaku (jumlah & durasi halaman, bounce/exit rate, page value)
   - log1p + StandardScaler, k=5 (dipilih dari elbow & silhouette, lihat model_info.json)
   - dilatih HANYA pada data training; label Revenue tidak dipakai saat clustering,
     hanya untuk menghitung conversion rate tiap persona setelahnya.

Jalankan:  python train_model.py
Output  :  model/rf_purchase_model.joblib, model/kmeans_persona.joblib,
           model/model_info.json, model/test_predictions.csv, model/persona_map.csv
"""
import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, average_precision_score,
                             confusion_matrix, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score,
                             roc_curve, silhouette_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from core import CATEGORICAL, CLUSTER_FEATURES, FEATURES, NUMERIC, persona_matrix

RANDOM_STATE = 42
THRESHOLD = 0.354
N_CLUSTERS = 5
DATA_PATH = "online_shoppers_intention.csv"
TARGET = "Revenue"
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

PERSONA_TEXT = {
    "Langsung Pergi": "Membuka satu halaman lalu keluar. Bounce rate dan exit rate maksimum.",
    "Lihat Sekilas": "Melihat belasan halaman produk tanpa membuka halaman akun. Sesi singkat.",
    "Cek Akun & Produk": "Membuka halaman akun/administrasi lalu melihat produk. Sebagian besar pengunjung lama.",
    "Riset Mendalam": "Sesi panjang: puluhan halaman produk, ikut membaca halaman informasi.",
    "Siap Checkout": "Mengunjungi halaman yang biasanya mendahului transaksi (page value > 0).",
}


def load_data():
    df = pd.read_csv(DATA_PATH).drop_duplicates().reset_index(drop=True)
    for c in CATEGORICAL:
        df[c] = df[c].astype(str)
    df[TARGET] = df[TARGET].astype(int)
    return df


def build_rf():
    pre = ColumnTransformer([
        ("num", StandardScaler(), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])
    rf = RandomForestClassifier(n_estimators=700, max_depth=8, min_samples_leaf=2,
                                max_features=0.3, random_state=RANDOM_STATE, n_jobs=-1)
    return Pipeline([("preprocess", pre), ("model", rf)])


def name_clusters(train, labels):
    """Beri nama persona berdasarkan karakteristik pusat cluster (bukan urutan cluster),
    supaya nama tetap benar walaupun nomor cluster berubah."""
    g = train.assign(c=labels).groupby("c")
    mean = g[CLUSTER_FEATURES].mean()
    names, left = {}, list(mean.index)

    def take(cid, name):
        names[cid] = name
        left.remove(cid)

    take(mean.loc[left, "BounceRates"].idxmax(), "Langsung Pergi")
    take(mean.loc[left, "PageValues"].idxmax(), "Siap Checkout")
    take(mean.loc[left, "Informational"].idxmax(), "Riset Mendalam")
    take(mean.loc[left, "Administrative"].idxmax(), "Cek Akun & Produk")
    take(left[0], "Lihat Sekilas")
    return names


def main():
    df = load_data()
    X, y = df[FEATURES], df[TARGET]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y,
                                              random_state=RANDOM_STATE)
    print(f"Data: {df.shape}  Train: {len(X_tr)}  Test: {len(X_te)}")

    # ---------------- 1. Random Forest
    rf = build_rf().fit(X_tr, y_tr)
    proba = rf.predict_proba(X_te)[:, 1]
    pred = (proba >= THRESHOLD).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_te, pred).ravel()
    metrics = {
        "roc_auc": round(roc_auc_score(y_te, proba), 4),
        "pr_auc": round(average_precision_score(y_te, proba), 4),
        "precision": round(precision_score(y_te, pred), 4),
        "recall": round(recall_score(y_te, pred), 4),
        "f1": round(f1_score(y_te, pred), 4),
        "accuracy": round(accuracy_score(y_te, pred), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }
    print("Random Forest:", json.dumps(metrics))

    fpr, tpr, _ = roc_curve(y_te, proba)
    prec, rec, _ = precision_recall_curve(y_te, proba)
    idx_roc = np.linspace(0, len(fpr) - 1, 120).astype(int)
    idx_pr = np.linspace(0, len(prec) - 1, 120).astype(int)
    curves = {
        "roc": {"fpr": fpr[idx_roc].round(4).tolist(), "tpr": tpr[idx_roc].round(4).tolist()},
        "pr": {"recall": rec[idx_pr].round(4).tolist(), "precision": prec[idx_pr].round(4).tolist()},
    }

    names = rf.named_steps["preprocess"].get_feature_names_out()
    agg = {}
    for n, v in zip(names, rf.named_steps["model"].feature_importances_):
        raw = n.split("__", 1)[1]
        base = next((c for c in CATEGORICAL if raw.startswith(c + "_")), raw)
        agg[base] = agg.get(base, 0) + float(v)
    importance = dict(sorted(agg.items(), key=lambda kv: kv[1], reverse=True))

    # ---------------- 2. K-Means persona
    M_tr = persona_matrix(X_tr)
    scaler = StandardScaler().fit(M_tr)
    Z_tr = scaler.transform(M_tr)

    k_search = []
    for k in range(2, 9):
        km_k = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(Z_tr)
        sil = silhouette_score(Z_tr, km_k.labels_, sample_size=4000, random_state=RANDOM_STATE)
        k_search.append({"k": k, "inertia": round(float(km_k.inertia_), 1), "silhouette": round(float(sil), 4)})
    print("Pencarian k:", k_search)

    km = KMeans(n_clusters=N_CLUSTERS, n_init=10, random_state=RANDOM_STATE).fit(Z_tr)
    cid_names = name_clusters(X_tr, km.labels_)

    tr = X_tr.assign(Revenue=y_tr.values, c=km.labels_)
    personas = {}
    for cid, name in cid_names.items():
        part = tr[tr.c == cid]
        med = part[CLUSTER_FEATURES].median()
        personas[int(cid)] = {
            "id": int(cid),
            "name": name,
            "description": PERSONA_TEXT[name],
            "size": int(len(part)),
            "share": round(len(part) / len(tr), 4),
            "conversion": round(float(part.Revenue.mean()), 4),
            "median": {c: round(float(med[c]), 4) for c in CLUSTER_FEATURES},
            "returning_share": round(float((part.VisitorType == "Returning_Visitor").mean()), 4),
        }
        print(f"  {name:<18} n={len(part):>5}  konversi={part.Revenue.mean():.1%}")

    # Peta 2D (PCA) untuk visualisasi cluster
    pca = PCA(n_components=2, random_state=RANDOM_STATE).fit(Z_tr)
    sample = np.random.RandomState(RANDOM_STATE).choice(len(Z_tr), 2500, replace=False)
    pc = pca.transform(Z_tr[sample])
    pd.DataFrame({
        "PC1": pc[:, 0].round(4), "PC2": pc[:, 1].round(4),
        "Persona": [cid_names[c] for c in km.labels_[sample]],
        "Revenue": y_tr.values[sample],
    }).to_csv("model/persona_map.csv", index=False)

    # Prediksi data uji (untuk halaman Uji Data Test & Simulasi Strategi)
    test_out = X_te.copy()
    test_out["Revenue"] = y_te.values
    test_out["Probabilitas"] = proba.round(5)
    test_out["Persona"] = [cid_names[c] for c in km.predict(scaler.transform(persona_matrix(X_te)))]
    test_out.insert(0, "row_id", X_te.index)
    test_out.to_csv("model/test_predictions.csv", index=False)

    # Batas input form & kurva what-if
    quantiles = {c: {"min": float(df[c].min()), "median": float(df[c].median()),
                     "p99": float(df[c].quantile(0.99)), "max": float(df[c].max())}
                 for c in NUMERIC}

    options = {c: sorted(df[c].unique().tolist(), key=lambda s: (len(s), s)) for c in CATEGORICAL}
    options["Month"] = [m for m in MONTHS if m in options["Month"]]

    os.makedirs("model", exist_ok=True)
    joblib.dump(rf, "model/rf_purchase_model.joblib", compress=3)
    joblib.dump({"scaler": scaler, "kmeans": km}, "model/kmeans_persona.joblib")
    info = {
        "threshold": THRESHOLD,
        "numeric_features": NUMERIC,
        "categorical_features": CATEGORICAL,
        "category_options": options,
        "feature_quantiles": quantiles,
        "test_metrics": metrics,
        "curves": curves,
        "feature_importance": importance,
        "n_train": int(len(X_tr)),
        "n_test": int(len(X_te)),
        "positive_rate": round(float(y.mean()), 4),
        "kmeans": {"k": N_CLUSTERS, "features": CLUSTER_FEATURES, "search": k_search},
        "personas": personas,
    }
    with open("model/model_info.json", "w") as f:
        json.dump(info, f, indent=2)
    print("Selesai. Artefak tersimpan di folder model/")


if __name__ == "__main__":
    main()
