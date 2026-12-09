"""Held-out predictions and evaluation evidence."""
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from core import FEATURES, LABELS
from workspace_ui import (
    ACCENT, MUTED, contribution_view, dec, display_table, feature_table, load_test,
    num, page_header, pct, persona_frame, prediction,
)


def render_test(engine):
    test = load_test()
    page_header("Data Uji",
                "Bandingkan prediksi yang tersimpan dengan pembelian yang tercatat pada sesi yang disisihkan saat pelatihan.")
    st.caption(f"{num(len(test))} sesi uji · Ambang klasifikasi {pct(engine.threshold)}.")
    actual = test["Revenue"].eq(1)
    predicted = test["Probabilitas"].ge(engine.threshold)
    test["Prediksi"] = predicted
    test["Hasil"] = np.select(
        [predicted & actual, ~predicted & actual, predicted & ~actual],
        ["Pembeli terdeteksi", "Pembeli terlewat", "Salah prediksi membeli"],
        default="Tidak membeli, prediksi tepat",
    )
    outcomes = ["Semua hasil", "Pembeli terdeteksi", "Pembeli terlewat", "Salah prediksi membeli",
                "Tidak membeli, prediksi tepat"]
    counts = test["Hasil"].value_counts()
    one, two = st.columns(2)
    outcome = one.selectbox("Jenis hasil", outcomes, key="draft_test_outcome",
                            format_func=lambda value: f"{value} ({num(len(test) if value == outcomes[0] else counts.get(value, 0))})")
    segment = two.selectbox("Segmen", ["Semua segmen", *persona_frame(engine)["name"]], key="draft_test_segment")
    filtered = test
    if outcome != outcomes[0]:
        filtered = filtered[filtered["Hasil"] == outcome]
    if segment != "Semua segmen":
        filtered = filtered[filtered["Persona"] == segment]
    if filtered.empty:
        st.info("Kombinasi filter ini tidak memiliki sesi. Pilih jenis hasil atau segmen lain.")
        return

    field, action = st.columns(2, vertical_alignment="bottom")
    key = "draft_test_position"
    if st.session_state.get(key, 1) > len(filtered):
        st.session_state[key] = 1
    if action.button("Pilih sesi acak", key="test_shuffle"):
        st.session_state[key] = int(np.random.randint(len(filtered))) + 1
    number = field.number_input(f"Nomor sesi dalam {num(len(filtered))} hasil", min_value=1, max_value=len(filtered),
                                value=1 if key not in st.session_state else None, key=key)
    row = filtered.iloc[number - 1]
    actual_text = "Membeli" if row["Revenue"] else "Tidak membeli"
    st.header("Hasil pada sesi terpilih")
    with st.container(key="decision"):
        st.metric("Skor pembelian tersimpan", pct(row["Probabilitas"], 2))
        st.write(f"**{prediction(row['Prediksi'])}.** Hasil tercatat: {actual_text.lower()}.")
        st.caption(f"{row['Hasil']} · {row['Persona']} · ID baris dataset {row['row_id']}")
    with st.expander("Lihat nilai fitur sesi"):
        display_table(feature_table(row[FEATURES]))
    explanation = engine.explain(engine.frame(row[FEATURES].to_dict()))
    contribution_view(explanation, explanation.attrs["bias"])


def render_model(engine):
    info = engine.info
    metrics = info["test_metrics"]
    page_header("Performa Model",
                f"Random Forest · {num(info['n_test'])} sesi uji · ambang klasifikasi {pct(engine.threshold)}.")
    st.caption("Skor dan metrik berasal dari evaluasi yang tersimpan. Hasil pada toko lain atau trafik saat ini belum diukur.")
    st.header("Deteksi pembeli pada ambang model")
    with st.container(key="decision"):
        first, second = st.columns(2)
        first.metric("Recall pembeli", pct(metrics["recall"]))
        second.metric("Precision prediksi membeli", pct(metrics["precision"]))
        st.caption("Recall menghitung porsi pembeli aktual yang terdeteksi. Precision menghitung porsi prediksi membeli yang tepat.")
    cm = metrics["confusion_matrix"]
    display_table(pd.DataFrame([
        {"Pembelian aktual": "Membeli", "Diprediksi membeli": num(cm["tp"]), "Diprediksi tidak membeli": num(cm["fn"])},
        {"Pembelian aktual": "Tidak membeli", "Diprediksi membeli": num(cm["fp"]), "Diprediksi tidak membeli": num(cm["tn"])},
    ]))
    st.caption("Confusion matrix · jumlah sesi menurut pembelian aktual dan kelas hasil prediksi.")
    display_table(pd.DataFrame([
        {"Metrik": "PR-AUC (Average Precision)", "Nilai": dec(metrics["pr_auc"], 3),
         "Arti": "Ringkasan precision dan recall di berbagai ambang."},
        {"Metrik": "ROC-AUC", "Nilai": dec(metrics["roc_auc"], 3),
         "Arti": "Kemampuan model mengurutkan sesi pembeli di atas sesi tanpa pembelian."},
        {"Metrik": "F1", "Nilai": dec(metrics["f1"], 3), "Arti": "Rata-rata harmonik precision dan recall."},
        {"Metrik": "Akurasi", "Nilai": pct(metrics["accuracy"]), "Arti": "Porsi semua kelas yang diprediksi dengan tepat."},
    ]))

    st.header("Kinerja di berbagai ambang")
    name = st.radio("Kurva evaluasi", ["Precision–Recall", "ROC"], horizontal=True, key="draft_model_curve")
    if name == "ROC":
        roc = pd.DataFrame(info["curves"]["roc"])
        curve = alt.Chart(roc).mark_line(color=ACCENT).encode(
            x=alt.X("fpr:Q", title="False positive rate"), y=alt.Y("tpr:Q", title="True positive rate"),
            tooltip=[alt.Tooltip("fpr:Q", format=".3f"), alt.Tooltip("tpr:Q", format=".3f")],
        )
        reference = alt.Chart(pd.DataFrame({"a": [0, 1]})).mark_line(
            strokeDash=[4, 4], color=MUTED,
        ).encode(x="a:Q", y="a:Q")
        st.caption("Garis putus-putus menunjukkan acuan pengurutan acak.")
    else:
        pr = pd.DataFrame(info["curves"]["pr"])
        curve = alt.Chart(pr).mark_line(color=ACCENT).encode(
            x=alt.X("recall:Q", title="Recall"),
            y=alt.Y("precision:Q", title="Precision", scale=alt.Scale(domain=[0, 1])),
            tooltip=[alt.Tooltip("recall:Q", format=".3f"), alt.Tooltip("precision:Q", format=".3f")],
        )
        reference = alt.Chart(pd.DataFrame({"y": [info["positive_rate"]]})).mark_rule(
            strokeDash=[4, 4], color=MUTED,
        ).encode(y="y:Q")
        st.caption(f"Garis putus-putus menunjukkan proporsi pembelian pada dataset, {pct(info['positive_rate'])}.")
    st.altair_chart((reference + curve).properties(height=250), width="stretch", theme=None)

    with st.expander("Lihat feature importance"):
        st.caption("Nilai ini menunjukkan peran fitur di seluruh Random Forest. Kontribusi per sesi tersedia "
                   "di Analisis Pengunjung. Keduanya tidak mengukur efek sebab-akibat.")
        importance = pd.DataFrame(info["feature_importance"].items(), columns=["ID", "Bobot"])
        importance["Fitur"] = importance["ID"].map(LABELS)
        chart = alt.Chart(importance.head(8)).mark_bar(color=ACCENT, size=15).encode(
            y=alt.Y("Fitur:N", sort="-x", title=None),
            x=alt.X("Bobot:Q", title="Feature importance", axis=alt.Axis(format=".0%")),
            tooltip=["Fitur", alt.Tooltip("Bobot:Q", format=".2%")],
        ).properties(height=240)
        st.altair_chart(chart, width="stretch", theme=None)
        display_table(importance.assign(Bobot=importance["Bobot"].map(pct))[["Fitur", "Bobot"]])
