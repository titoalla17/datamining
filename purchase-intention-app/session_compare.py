"""Compare two independently scored sessions."""
import altair as alt
import pandas as pd
import streamlit as st

from core import EXAMPLES, FEATURES, LABELS
from session_ui import render_fields, show_errors
from validation import InputValidationError
from workspace_ui import (
    ACCENT, DOWN, display_table, feature_table, page_header, pct,
    points, prediction, value_text,
)


def input_profile(engine, key, example_index):
    st.header(f"Sesi {key}")
    options = list(EXAMPLES)
    source_key = f"draft_compare_{key}"
    example = st.selectbox(f"Profil dasar sesi {key}", options,
                           index=example_index if source_key not in st.session_state else 0, key=source_key)
    edited = st.checkbox(f"Edit nilai sesi {key}", key=f"draft_compare_edit_{key}")
    if edited:
        st.caption("Editor diisi dari contoh yang dipilih. Ubah nilai yang ingin dibandingkan.")
        return f"Edit contoh {example}", render_fields(engine, f"compare_{key}_{options.index(example)}", EXAMPLES[example])
    with st.expander(f"Lihat 17 nilai sesi {key}"):
        display_table(feature_table(EXAMPLES[example]))
    return f"Contoh dataset · {example}", EXAMPLES[example]


def render_comparison(engine):
    page_header("Bandingkan Sesi",
                "Bandingkan skor, segmen, dan saran marketing dari dua profil. Setiap profil dinilai secara terpisah.")
    left, right = st.columns(2)
    with left:
        a = input_profile(engine, "A", 1)
    with right:
        b = input_profile(engine, "B", 0)

    profiles = (a, b)
    saved = st.session_state.get("comparison_result")
    changed = saved is not None and saved[0] != profiles
    if changed:
        st.session_state.pop("comparison_result")
        saved = None
    if st.button("Bandingkan profil", type="primary", key="compare_sessions"):
        results = []
        with st.spinner("Menilai kedua profil…"):
            for key, (_, data) in zip(("A", "B"), profiles):
                try:
                    results.append(engine.analyze(data))
                except InputValidationError as exc:
                    st.markdown(f"**Periksa sesi {key}**")
                    show_errors(exc)
        if len(results) != 2:
            return
        saved = st.session_state["comparison_result"] = (profiles, results)
    if saved is None:
        st.info("Profil berubah. Bandingkan kembali untuk memperbarui hasil." if changed else
                "Pilih dua profil, lalu klik Bandingkan profil.")
        return

    _, results = saved
    first, second = results
    st.header("Hasil perbandingan")
    with st.container(key="decision"):
        columns = st.columns(2)
        for col, key, (source, _), result in zip(columns, ("A", "B"), profiles, results):
            with col:
                st.markdown(f"**Sesi {key}**")
                st.caption(source)
                st.metric(f"Skor pembelian sesi {key}", pct(result["probability"], 2))
                st.write(prediction(result["label"]))
                st.markdown(f"**Segmen · {result['persona']['name']}**")
                st.write(result["action"])
        delta = (second["probability"] - first["probability"]) * 100
        st.metric("Selisih B terhadap A", points(delta))
        st.caption(f"Ambang klasifikasi {pct(engine.threshold)}. Selisih skor dinyatakan dalam poin persentase.")

    st.header("Perbandingan fitur dan kontribusi")
    st.caption("Kontribusi Saabas menunjukkan bagaimana model membentuk kedua skor. "
               "Selisihnya tidak mengukur efek suatu perubahan terhadap pembelian.")
    explanation = [r["explanation"].set_index("feature")["contribution"] for r in results]
    rows = []
    for field in FEATURES:
        ca, cb = (float(e.loc[field]) * 100 for e in explanation)
        rows.append({"Fitur": LABELS[field], "Nilai A": value_text(field, first["row"][field]),
                     "Nilai B": value_text(field, second["row"][field]), "Sesi A": ca, "Sesi B": cb,
                     "Selisih": cb - ca})
    table = pd.DataFrame(rows).sort_values("Selisih", key=lambda s: s.abs(), ascending=False)
    top = table.head(6).melt(id_vars="Fitur", value_vars=["Sesi A", "Sesi B"], var_name="Sesi", value_name="Poin")
    chart = alt.Chart(top).mark_bar().encode(
        y=alt.Y("Fitur:N", title=None, sort=table.head(6)["Fitur"].tolist()),
        yOffset="Sesi:N", x=alt.X("Poin:Q", title="Kontribusi (poin persentase)"),
        color=alt.Color("Sesi:N", scale=alt.Scale(domain=["Sesi A", "Sesi B"], range=[ACCENT, DOWN]),
                        legend=alt.Legend(orient="top", title=None)),
        tooltip=["Fitur", "Sesi", alt.Tooltip("Poin:Q", format="+.2f")],
    ).properties(height=240)
    st.altair_chart(chart, width="stretch", theme=None)
    display_table(table.assign(**{
        name: table[name].map(points) for name in ("Sesi A", "Sesi B", "Selisih")
    }).rename(columns={"Sesi A": "Kontribusi A", "Sesi B": "Kontribusi B", "Selisih": "Selisih B − A"}))
    report = pd.DataFrame([
        {"Sesi": key, "Probabilitas": r["probability"], "Prediksi": r["label"],
         "Persona": r["persona"]["name"], "Aksi": r["action"], "Sumber": source}
        for key, (source, _), r in zip(("A", "B"), profiles, results)
    ])
    st.download_button("Unduh ringkasan perbandingan", report.to_csv(index=False), "perbandingan_sesi.csv",
                       "text/csv", on_click="ignore")
