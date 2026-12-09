"""Decision-support page: compare two independent, fully specified sessions."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from core import CATEGORICAL, EXAMPLES, FEATURES, LABELS, NUMERIC, fmt_value
from validation import InputValidationError


def _input_session(engine, key, example_index):
    names = list(EXAMPLES)
    example = st.selectbox("Sumber profil", names, index=example_index, key=f"cmp_source_{key}")
    original = EXAMPLES[example]
    custom = st.checkbox("Edit fitur sesi", key=f"cmp_edit_{key}")
    if not custom:
        return dict(original)
    data = {}
    with st.expander("17 fitur sesi", expanded=True):
        for field in NUMERIC:
            data[field] = st.text_input(LABELS[field], value=str(original[field]),
                                        key=f"cmp_{key}_{example}_{field}")
        for field in CATEGORICAL:
            options = engine.options[field]
            data[field] = st.selectbox(LABELS[field], options, index=options.index(str(original[field])),
                                       key=f"cmp_{key}_{example}_{field}")
    return data


def render_comparison(engine):
    st.title("Perbandingan Sesi Pengunjung")
    st.caption("Bandingkan dua profil menggunakan Random Forest dan K-Means yang sama dengan Analisis Sesi.")
    st.info("Gunakan fitur analytics yang tersedia dan sah untuk kedua sesi. Ini analisis sesi, bukan pelacakan Shopee secara real-time atau bukti sebab-akibat.")
    left, right = st.columns(2)
    with left:
        st.subheader("Sesi A")
        a = _input_session(engine, "a", 1)
    with right:
        st.subheader("Sesi B")
        b = _input_session(engine, "b", 0)
    try:
        results = [engine.analyze(a), engine.analyze(b)]
    except InputValidationError as exc:
        st.error(str(exc))
        return
    for col, r in zip((left, right), results):
        with col:
            st.metric("Skor peluang membeli", f"{r['probability']:.2%}")
            st.progress(float(r["probability"]))
            st.write("**Prediksi:** " + ("Membeli" if r["label"] else "Tidak membeli"))
            st.write("**Persona:** " + r["persona"]["name"])
            st.write("**Saran marketing:** " + r["action"])
    first, second = results
    delta = (second["probability"] - first["probability"]) * 100
    st.metric("Selisih skor B - A", f"{delta:+.2f} pp")
    st.caption(f"Ambang klasifikasi: {engine.threshold:.2%}. Skor bukan jaminan pembelian; aturan marketing bukan keluaran model yang dilatih.")
    if abs(delta) < 1e-9:
        st.write("Kedua sesi memiliki skor yang sama.")
    else:
        st.write(f"Sesi {'B' if delta > 0 else 'A'} memiliki skor pembelian lebih tinggi. Prioritas promosi tetap bergantung pada biaya dan konteks bisnis.")
    st.subheader("Perbandingan fitur dan kontribusi")
    explanation = [r["explanation"].set_index("feature")["contribution"] for r in results]
    rows = []
    for field in FEATURES:
        ca, cb = (float(e.get(field, 0)) * 100 for e in explanation)
        rows.append({"Fitur": LABELS[field], "Sesi A": fmt_value(field, first["row"][field]),
                     "Sesi B": fmt_value(field, second["row"][field]),
                     "Kontribusi A (pp)": ca, "Kontribusi B (pp)": cb,
                     "Selisih (pp)": cb - ca})
    table = pd.DataFrame(rows).sort_values("Selisih (pp)", key=lambda s: s.abs(), ascending=False)
    st.dataframe(table, hide_index=True, width="stretch", column_config={
        field: st.column_config.NumberColumn(field, format="%+.2f")
        for field in ["Kontribusi A (pp)", "Kontribusi B (pp)", "Selisih (pp)"]})
    st.bar_chart(table.set_index("Fitur")[["Kontribusi A (pp)", "Kontribusi B (pp)"]], horizontal=True, stack=False)
    st.caption("Kontribusi adalah dekomposisi prediksi Saabas, bukan estimasi efek perubahan fitur terhadap pembelian.")
    # A safe, fixed-column report; no identifiers or raw user-supplied text.
    report = pd.DataFrame([{"Sesi": key, "Probabilitas": r["probability"], "Prediksi": r["label"],
                            "Persona": r["persona"]["name"], "Aksi": r["action"]} for key, r in zip(("A", "B"), results)])
    st.download_button("Unduh ringkasan perbandingan", report.to_csv(index=False).encode("utf-8"),
                       "perbandingan_sesi.csv", "text/csv")
