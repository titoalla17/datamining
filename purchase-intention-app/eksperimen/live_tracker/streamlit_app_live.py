"""
Dashboard Streamlit - Prediksi Intensi Pembelian Pengunjung E-Commerce
(mengikuti Session 14: st.write, st.columns, st.sidebar)

Jalankan dari folder utama proyek:
    streamlit run streamlit_app.py

Menu "Deteksi Live E-Commerce" menampilkan sesi nyata Shopee/Tokopedia yang
direkam ekstensi browser (dikirim ke server Flask, disimpan di data/).
"""
import json
import os

import altair as alt
import joblib
import pandas as pd
import streamlit as st

import live_tracker

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
st.set_page_config(page_title="Prediksi Intensi Pembelian", page_icon="🛒", layout="wide")


@st.cache_resource
def load_model():
    model = joblib.load(os.path.join(BASE_DIR, "model", "rf_purchase_model.joblib"))
    with open(os.path.join(BASE_DIR, "model", "model_info.json")) as f:
        info = json.load(f)
    return model, info


@st.cache_data
def load_data():
    df = pd.read_csv(os.path.join(BASE_DIR, "online_shoppers_intention.csv")).drop_duplicates()
    df["Revenue"] = df["Revenue"].astype(int)
    df["Status"] = df["Revenue"].map({1: "Membeli", 0: "Tidak Membeli"})
    return df


model, INFO = load_model()
THRESHOLD = INFO["threshold"]
NUMERIC = INFO["numeric_features"]
CATEGORICAL = INFO["categorical_features"]
OPTIONS = INFO["category_options"]
COLORS = alt.Scale(domain=["Membeli", "Tidak Membeli"], range=["#1b7f4b", "#b4452f"])


def predict_df(X: pd.DataFrame) -> pd.DataFrame:
    X = X.copy()
    for c in NUMERIC:
        X[c] = pd.to_numeric(X[c], errors="coerce").fillna(0)
    for c in CATEGORICAL:
        X[c] = X[c].astype(str)
    proba = model.predict_proba(X[NUMERIC + CATEGORICAL])[:, 1]
    X["Probabilitas_Membeli"] = proba.round(4)
    X["Prediksi"] = (proba >= THRESHOLD).astype(int)
    X["Label"] = X["Prediksi"].map({1: "Membeli", 0: "Tidak Membeli"})
    return X


# ---------------- Sidebar ----------------
st.sidebar.title("🛒 Kelompok 3")
st.sidebar.write("Prediksi Intensi Pembelian Pengunjung E-Commerce menggunakan Random Forest.")
page = st.sidebar.radio("Menu", ["Prediksi Satu Sesi", "Deteksi Live E-Commerce",
                                "Prediksi Batch (CSV)", "Dashboard Data & Model"])
st.sidebar.markdown("---")
st.sidebar.caption(
    f"Model: Random Forest (700 trees, max_depth=8, min_samples_leaf=2, max_features=0.3)  \n"
    f"Threshold: {THRESHOLD}")

# ---------------- Halaman 1: Prediksi satu sesi ----------------
if page == "Prediksi Satu Sesi":
    st.title("Prediksi Intensi Pembelian")
    st.write("Masukkan data aktivitas satu sesi kunjungan, lalu klik **Prediksi**.")

    with st.form("form_prediksi"):
        st.subheader("Aktivitas halaman")
        c1, c2, c3 = st.columns(3)
        administrative = c1.number_input("Administrative (halaman)", 0, 100, 1)
        administrative_d = c1.number_input("Administrative_Duration (detik)", 0.0, 10000.0, 9.0)
        informational = c2.number_input("Informational (halaman)", 0, 100, 0)
        informational_d = c2.number_input("Informational_Duration (detik)", 0.0, 10000.0, 0.0)
        product = c3.number_input("ProductRelated (halaman)", 0, 1000, 18)
        product_d = c3.number_input("ProductRelated_Duration (detik)", 0.0, 100000.0, 609.0)

        st.subheader("Metrik Google Analytics")
        c1, c2, c3, c4 = st.columns(4)
        bounce = c1.number_input("BounceRates", 0.0, 0.2, 0.003, step=0.001, format="%.4f")
        exit_r = c2.number_input("ExitRates", 0.0, 0.2, 0.025, step=0.001, format="%.4f")
        page_values = c3.number_input("PageValues", 0.0, 500.0, 0.0, step=1.0,
                                      help="Fitur paling berpengaruh pada model")
        special = c4.select_slider("SpecialDay", [0.0, 0.2, 0.4, 0.6, 0.8, 1.0], 0.0)

        st.subheader("Karakteristik pengunjung")
        c1, c2, c3, c4 = st.columns(4)
        month = c1.selectbox("Month", OPTIONS["Month"], index=OPTIONS["Month"].index("Nov"))
        visitor = c2.selectbox("VisitorType", OPTIONS["VisitorType"],
                               index=OPTIONS["VisitorType"].index("Returning_Visitor"))
        weekend = c3.selectbox("Weekend", ["False", "True"])
        os_ = c4.selectbox("OperatingSystems", OPTIONS["OperatingSystems"], index=1)
        c1, c2, c3, _ = st.columns(4)
        browser = c1.selectbox("Browser", OPTIONS["Browser"], index=1)
        region = c2.selectbox("Region", OPTIONS["Region"])
        traffic = c3.selectbox("TrafficType", OPTIONS["TrafficType"], index=1)

        submitted = st.form_submit_button("Prediksi", type="primary")

    if submitted:
        row = pd.DataFrame([{
            "Administrative": administrative, "Administrative_Duration": administrative_d,
            "Informational": informational, "Informational_Duration": informational_d,
            "ProductRelated": product, "ProductRelated_Duration": product_d,
            "BounceRates": bounce, "ExitRates": exit_r, "PageValues": page_values,
            "SpecialDay": special, "Month": month, "VisitorType": visitor, "Weekend": weekend,
            "OperatingSystems": os_, "Browser": browser, "Region": region, "TrafficType": traffic,
        }])
        res = predict_df(row).iloc[0]
        proba = float(res["Probabilitas_Membeli"])

        st.markdown("---")
        c1, c2 = st.columns([1, 2])
        c1.metric("Probabilitas membeli", f"{proba:.1%}", f"threshold {THRESHOLD}", delta_color="off")
        if res["Prediksi"] == 1:
            c2.success("### Pengunjung diprediksi **MEMBELI** (Revenue = 1)\n"
                       "Sesi ini mirip sesi yang berakhir transaksi. Cocok ditindaklanjuti dengan promo "
                       "atau pengingat checkout.")
        else:
            c2.error("### Pengunjung diprediksi **TIDAK MEMBELI** (Revenue = 0)\n"
                     "Sesi ini lebih mirip sesi yang berakhir tanpa transaksi.")
        st.progress(min(proba, 1.0))

# ---------------- Halaman 2: Prediksi batch ----------------
elif page == "Prediksi Batch (CSV)":
    st.title("Prediksi Batch dari File CSV")
    st.write("Unggah file CSV dengan kolom yang sama seperti dataset "
             "(kolom `Revenue` boleh ada atau tidak). Contoh: `online_shoppers_intention.csv`.")
    file = st.file_uploader("Pilih file CSV", type="csv")
    if file is not None:
        df_in = pd.read_csv(file)
        missing = [c for c in NUMERIC + CATEGORICAL if c not in df_in.columns]
        if missing:
            st.error(f"Kolom berikut tidak ditemukan: {', '.join(missing)}")
        else:
            out = predict_df(df_in)
            c1, c2, c3 = st.columns(3)
            c1.metric("Jumlah sesi", f"{len(out):,}")
            c2.metric("Diprediksi membeli", f"{int(out['Prediksi'].sum()):,}")
            c3.metric("Persentase membeli", f"{out['Prediksi'].mean():.1%}")
            front = ["Label", "Probabilitas_Membeli"]
            out = out[front + [c for c in out.columns if c not in front + ["Prediksi"]] + ["Prediksi"]]
            st.dataframe(out.sort_values("Probabilitas_Membeli", ascending=False),
                         width="stretch", height=400)
            st.download_button("Unduh hasil prediksi (CSV)", out.to_csv(index=False).encode(),
                               "hasil_prediksi.csv", "text/csv")

# ---------------- Halaman: Deteksi live Shopee / Tokopedia ----------------
elif page == "Deteksi Live E-Commerce":
    st.title("Deteksi Live dari Shopee & Tokopedia")
    st.write("Sesi belanja nyata direkam oleh ekstensi browser (`browser_extension/`), dikirim ke server "
             "Flask, diubah menjadi 17 fitur dataset, lalu diprediksi model yang sama.")
    with st.expander("Cara menyalakan perekaman live"):
        st.markdown(
            "1. Jalankan server penerima: `cd flask_app` lalu `python app.py` (biarkan terbuka).\n"
            "2. Pasang ekstensi: `chrome://extensions` atau `edge://extensions`, aktifkan **Developer mode**, "
            "**Load unpacked**, pilih folder `browser_extension`.\n"
            "3. Belanja di shopee.co.id / tokopedia.com. Sesi muncul di bawah dan diperbarui otomatis.")

    def show_result(r, title):
        f = r["features"]
        c1, c2 = st.columns([1, 2])
        c1.metric("Probabilitas membeli", f"{r['probability']:.1%}", f"threshold {THRESHOLD}",
                  delta_color="off")
        msg = (f"### {title}: **{'MEMBELI' if r['prediction'] else 'TIDAK MEMBELI'}**\n"
               f"{r['site_label']} · {r['n_pages']} halaman · sumber: {r['traffic_source']}"
               + (" · **transaksi terdeteksi**" if r["converted"] else ""))
        (c2.success if r["prediction"] else c2.error)(msg)
        st.progress(min(float(r["probability"]), 1.0))
        for i in r["insights"]:
            st.markdown(f"- {i}")
        c1, c2 = st.columns([2, 3])
        with c1:
            st.markdown("**17 fitur yang dikirim ke model**")
            st.dataframe(pd.DataFrame({"Fitur": list(f), "Nilai": [str(v) for v in f.values()]}),
                         hide_index=True, width="stretch", height=420)
        with c2:
            st.markdown("**Halaman dalam sesi**")
            pages = pd.DataFrame(r["pages"])
            if not pages.empty:
                st.dataframe(pages[["label", "category", "seconds", "value", "url"]].rename(columns={
                    "label": "Halaman", "category": "Kategori", "seconds": "Detik",
                    "value": "Page value", "url": "URL"}), hide_index=True, width="stretch", height=420)

    @st.fragment(run_every="3s")
    def live_sessions():
        sessions = live_tracker.load_sessions()
        if not sessions:
            st.info("Belum ada sesi live. Pastikan server Flask berjalan dan ekstensi terpasang, "
                    "atau coba simulasi di bawah.")
            return
        c1, c2, c3 = st.columns(3)
        c1.metric("Sesi aktif", sum(not s["closed"] for s in sessions))
        c2.metric("Sesi terekam", len(sessions))
        c3.metric("Sesi bertransaksi", sum(s["converted"] for s in sessions))
        labels = {s["session_id"]: (f"{s['site_label']} · {s['n_pages']} halaman · "
                                    f"{s['probability']:.1%} {s['prediction_label']}"
                                    + (" · selesai" if s["closed"] else " · aktif"))
                  for s in sessions}
        sid = st.selectbox("Pilih sesi (terbaru di atas)", list(labels), format_func=labels.get)
        show_result(next(s for s in sessions if s["session_id"] == sid), "Sesi live")

    st.subheader("Sesi live")
    live_sessions()

    st.markdown("---")
    st.subheader("Simulasi tanpa ekstensi")
    st.caption("Satu URL per baris, boleh ditambah detik dan kata `keranjang` jika menekan tombol "
               "Masukkan Keranjang / Beli Sekarang di halaman itu.")
    urls = st.text_area("Daftar URL", height=170, value=(
        "https://shopee.co.id/ 15\n"
        "https://shopee.co.id/search?keyword=sepatu%20lari 40\n"
        "https://shopee.co.id/Sepatu-Lari-Pria-i.12345678.1111111 90\n"
        "https://shopee.co.id/Sepatu-Lari-Pria-Ringan-i.12345678.2222222 120 keranjang\n"
        "https://shopee.co.id/cart 35"))
    c1, c2 = st.columns(2)
    returning = c1.checkbox("Returning visitor")
    ref = c2.selectbox("Sumber kunjungan", ["", "https://www.google.com/", "https://www.instagram.com/"],
                       format_func=lambda x: {"": "Langsung", "https://www.google.com/": "Google",
                                              "https://www.instagram.com/": "Media sosial"}[x])
    if st.button("Prediksi simulasi", type="primary"):
        pvs = live_tracker.parse_url_list(urls)
        if not pvs:
            st.warning("Masukkan minimal satu URL yang diawali http.")
        else:
            sess = {"pageviews": pvs, "returning": returning, "referrer": ref,
                    "user_agent": "Mozilla/5.0 (Windows NT 10.0) Chrome/131.0"}
            show_result(live_tracker.analyze(sess, live_tracker.make_predictor(model), THRESHOLD,
                                             live_tracker.PageStats()), "Simulasi")

# ---------------- Halaman 3: Dashboard ----------------
else:
    df = load_data()
    m = INFO["test_metrics"]
    st.title("Dashboard Data & Model")

    st.subheader("Performa model pada data uji")
    cols = st.columns(6)
    for col, (k, v) in zip(cols, [("ROC-AUC", m["roc_auc"]), ("PR-AUC", m["pr_auc"]),
                                   ("Recall", m["recall"]), ("Precision", m["precision"]),
                                   ("F1-Score", m["f1"]), ("Accuracy", m["accuracy"])]):
        col.metric(k, f"{v:.4f}")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Confusion matrix** (data uji, threshold 0.354)")
        cm = m["confusion_matrix"]
        cm_df = pd.DataFrame([
            {"Aktual": "Tidak Membeli", "Prediksi": "Tidak Membeli", "n": cm["tn"]},
            {"Aktual": "Tidak Membeli", "Prediksi": "Membeli", "n": cm["fp"]},
            {"Aktual": "Membeli", "Prediksi": "Tidak Membeli", "n": cm["fn"]},
            {"Aktual": "Membeli", "Prediksi": "Membeli", "n": cm["tp"]},
        ])
        base = alt.Chart(cm_df).encode(
            x=alt.X("Prediksi:N", sort=["Tidak Membeli", "Membeli"], axis=alt.Axis(labelAngle=0)),
            y=alt.Y("Aktual:N", sort=["Tidak Membeli", "Membeli"]))
        heat = base.mark_rect().encode(color=alt.Color("n:Q", scale=alt.Scale(scheme="blues"), legend=None))
        text = base.mark_text(fontSize=20, fontWeight="bold").encode(
            text="n:Q", color=alt.condition(alt.datum.n > 1000, alt.value("white"), alt.value("#1d2433")))
        st.altair_chart((heat + text).properties(height=280), width="stretch")
    with c2:
        st.markdown("**Feature importance** (Random Forest, diagregasi per fitur asli)")
        imp = pd.DataFrame(list(INFO["feature_importance"].items()), columns=["Fitur", "Importance"]).head(10)
        st.altair_chart(alt.Chart(imp).mark_bar(color="#1f5f8b").encode(
            x="Importance:Q", y=alt.Y("Fitur:N", sort="-x")).properties(height=280),
            width="stretch")

    st.markdown("---")
    st.subheader("Eksplorasi data")
    c1, c2, c3 = st.columns(3)
    c1.metric("Total sesi (setelah deduplikasi)", f"{len(df):,}")
    c2.metric("Sesi membeli", f"{df['Revenue'].sum():,}")
    c3.metric("Proporsi kelas positif", f"{df['Revenue'].mean():.2%}")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Distribusi kelas Revenue**")
        cnt = df["Status"].value_counts().reset_index()
        cnt.columns = ["Status", "Jumlah"]
        st.altair_chart(alt.Chart(cnt).mark_bar().encode(
            x=alt.X("Status:N", title=None), y="Jumlah:Q",
            color=alt.Color("Status:N", scale=COLORS, legend=None)).properties(height=300),
            width="stretch")
    with c2:
        st.markdown("**Conversion rate per bulan**")
        month_order = OPTIONS["Month"]
        conv = df.groupby("Month")["Revenue"].mean().reindex(month_order).reset_index()
        conv.columns = ["Month", "Conversion"]
        st.altair_chart(alt.Chart(conv).mark_bar(color="#1f5f8b").encode(
            x=alt.X("Month:N", sort=month_order),
            y=alt.Y("Conversion:Q", axis=alt.Axis(format="%"))).properties(height=300),
            width="stretch")

    st.markdown("**Rata-rata fitur numerik per kelas**")
    feat = st.selectbox("Pilih fitur", NUMERIC, index=NUMERIC.index("PageValues"))
    avg = df.groupby("Status")[feat].mean().reset_index()
    st.altair_chart(alt.Chart(avg).mark_bar().encode(
        x=alt.X(f"{feat}:Q", title=f"Rata-rata {feat}"), y=alt.Y("Status:N", title=None),
        color=alt.Color("Status:N", scale=COLORS, legend=None)).properties(height=160),
        width="stretch")
