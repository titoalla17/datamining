"""Session entry and the single-session results workflow."""
import re

import altair as alt
import pandas as pd
import streamlit as st

from core import CATEGORICAL, DEFAULT_EXAMPLE, EXAMPLES, LABELS
from validation import COUNT_FIELDS, InputValidationError
from workspace_ui import (
    ACCENT, INK, MUTED, contribution_view, dec, display_table, feature_table,
    page_header, pct, prediction, value_text,
)

VISITOR_NAMES = {"New_Visitor": "Pengunjung baru", "Returning_Visitor": "Pengunjung kembali", "Other": "Lainnya"}
HELP = {
    "BounceRates": "Masukkan pecahan 0 sampai 1, misalnya 0,02 untuk 2%. Bounce rate mengukur proporsi kunjungan satu halaman tanpa interaksi lanjutan.",
    "ExitRates": "Masukkan pecahan 0 sampai 1. Exit rate mengukur proporsi tampilan suatu halaman yang menjadi tampilan terakhir dalam kunjungan.",
    "PageValues": "Metrik analytics yang mengaitkan halaman dengan nilai transaksi atau tujuan yang terjadi sesudah halaman dilihat. Gunakan nilai sumber tanpa mengubah mata uang.",
    "SpecialDay": "Kode 0 sampai 1 dari sumber data. Nilai lebih tinggi berarti lebih dekat dengan hari spesial dalam kalender sumber.",
}


def render_fields(engine, prefix, initial=None):
    values = {}
    initial = initial or {}

    def field(name, target=st):
        key = f"draft_{prefix}_{name}"
        value = initial.get(name)
        if name in CATEGORICAL:
            options = engine.options[name]
            formatting = None
            if name == "VisitorType":
                formatting = VISITOR_NAMES.__getitem__
            elif name == "Weekend":
                formatting = {"True": "Ya", "False": "Tidak"}.__getitem__
            values[name] = target.selectbox(
                LABELS[name], options, index=options.index(str(value)) if value is not None and key not in st.session_state else None,
                key=key, placeholder="Pilih nilai", **({"format_func": formatting} if formatting else {}),
            )
        else:
            label = LABELS[name] + (" (detik)" if name.endswith("_Duration") else "")
            default = "" if value is None or key in st.session_state else str(value).replace(".", ",")
            entered = target.text_input(label, value=default,
                                        key=key, help=HELP.get(name))
            values[name] = entered.strip().replace(",", ".")

    st.markdown("**Aktivitas halaman**")
    st.caption("Isi jumlah halaman dan total durasi tiap jenis halaman. Gunakan 0 jika memang tidak ada aktivitas.")
    for name in ("ProductRelated", "Administrative", "Informational"):
        left, right = st.columns(2)
        field(name, left)
        field(f"{name}_Duration", right)
    with st.expander("Metrik analytics"):
        st.caption("Salin empat nilai dari sumber analytics sesi.")
        for name in ("PageValues", "BounceRates", "ExitRates", "SpecialDay"):
            field(name)
    with st.expander("Konteks dan kode teknis"):
        st.caption("Gunakan kategori sumber. Kode sistem operasi, browser, wilayah dan trafik bersifat anonim "
                   "di dataset. Pemetaan ke nama perangkat, lokasi atau kanal tidak tersedia.")
        for name in CATEGORICAL:
            field(name)
    return values


def show_errors(exc):
    problems = []
    for message in re.split(r"; (?=\w+: )", str(exc)):
        name, separator, reason = message.partition(": ")
        if "kategori tidak dikenal" in reason:
            reason = "pilih kategori yang tersedia"
        problems.append(f"- {LABELS.get(name, name)}{separator}{reason}")
    st.error("Periksa nilai berikut sebelum menganalisis.\n\n" + "\n".join(problems))


def sensitivity(engine, result):
    section = st.expander("Simulasikan perubahan satu fitur", key="draft_sensitivity", on_change="rerun")
    if not section.open:
        return
    with section:
        st.caption("Kurva memperlihatkan respons skor saat satu nilai berubah dan fitur lain tetap. "
                   "Perubahan skor tidak mengukur dampak perubahan terhadap pembelian.")
        options = ["PageValues", "ExitRates", "ProductRelated", "ProductRelated_Duration",
                   "BounceRates", "Administrative", "Administrative_Duration"]
        feature = st.selectbox("Fitur yang diubah", options, format_func=LABELS.__getitem__,
                               key="draft_sensitivity_feature")
        frame = engine.frame(result["row"])
        with st.spinner("Menghitung kurva skor…"):
            curve = engine.sensitivity(frame, feature)
        curve["Skor"] = curve["Probabilitas"].map(lambda p: pct(p, 2))
        line = alt.Chart(curve).mark_line(color=ACCENT).encode(
            x=alt.X(f"{feature}:Q", title=LABELS[feature]),
            y=alt.Y("Probabilitas:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format=".0%"), title="Skor"),
            tooltip=[alt.Tooltip(f"{feature}:Q", title=LABELS[feature]), "Skor"],
        )
        threshold = alt.Chart(pd.DataFrame({"Ambang": [engine.threshold]})).mark_rule(
            strokeDash=[4, 4], color=MUTED,
        ).encode(y="Ambang:Q")
        current = alt.Chart(pd.DataFrame({
            feature: [float(frame.iloc[0][feature])], "Probabilitas": [result["probability"]],
        })).mark_point(filled=True, size=70, color=INK).encode(x=f"{feature}:Q", y="Probabilitas:Q")
        st.altair_chart((line + threshold + current).properties(height=220), width="stretch", theme=None,
                        key=f"sensitivity_{feature}")
        st.caption(f"Titik menandai nilai sesi. Garis putus-putus menandai ambang {pct(engine.threshold)}.")
        if not result["label"]:
            qualifying = curve.loc[curve["Probabilitas"].ge(engine.threshold), feature]
            if qualifying.empty:
                st.caption("Tidak ada nilai yang mencapai ambang dalam rentang yang disimulasikan.")
            else:
                closest = qualifying.loc[(qualifying - float(frame.iloc[0][feature])).abs().idxmin()]
                shown = value_text(feature, closest) if feature in COUNT_FIELDS else dec(closest, 4)
                unit = " detik" if feature.endswith("_Duration") else ""
                st.caption(f"Nilai simulasi terdekat yang mencapai ambang sekitar {shown}{unit}.")


def render_session(engine):
    page_header("Analisis Pengunjung",
                "Tinjau skor pembelian, segmen perilaku, dan aksi marketing untuk satu sesi.")
    mode = st.radio("Sumber sesi", ["Contoh dataset", "Input manual"], key="draft_session_mode")
    if mode == "Contoh dataset":
        examples = [DEFAULT_EXAMPLE, *(name for name in EXAMPLES if name != DEFAULT_EXAMPLE)]
        source = st.selectbox("Contoh dari UCI Online Shoppers", examples, key="draft_session_example")
        data = EXAMPLES[source]
        with st.expander("Lihat semua 17 nilai contoh"):
            display_table(feature_table(data))
    else:
        source = "Input manual"
        st.caption("Isi semua 17 fitur dari sesi yang sudah tercatat. Aplikasi tidak mengambil data dari browser.")
        data = render_fields(engine, "session")

    snapshot = (source, data)
    saved = st.session_state.get("session_result")
    changed = saved is not None and saved[0] != snapshot
    if changed:
        st.session_state.pop("session_result")
        saved = None
    submitted = st.button("Analisis sesi", type="primary", key="analyze_session")
    if submitted:
        try:
            with st.spinner("Menghitung skor dan kontribusi fitur…"):
                result = engine.analyze(data)
        except InputValidationError as exc:
            show_errors(exc)
            return
        saved = st.session_state["session_result"] = (snapshot, result)
    if saved is None:
        st.info("Data sesi berubah. Analisis kembali untuk memperbarui hasil." if changed else
                "Pilih atau lengkapi sumber sesi, lalu klik Analisis sesi untuk melihat hasil.")
        return

    _, result = saved
    st.header("Hasil analisis")
    st.caption(f"Sumber sesi · {source}")
    with st.container(key="decision"):
        left, right = st.columns([1, 2])
        left.metric("Skor pembelian", pct(result["probability"], 2))
        with right:
            st.markdown(f"**{prediction(result['label'])}**")
            st.caption(f"Ambang {pct(engine.threshold)} · Skor Random Forest tidak menjamin pembelian.")
        st.markdown(f"**Segmen · {result['persona']['name']}**")
        st.write(result["persona"]["description"])
        st.markdown("**Aksi marketing yang disarankan**")
        st.write(result["action"])
    st.caption("Aplikasi memilih aksi dari aturan tim berdasarkan segmen dan tingkat skor.")
    contribution_view(result["explanation"], result["base_rate"])
    sensitivity(engine, result)
