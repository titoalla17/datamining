"""CSV intake and score-based audience prioritization."""
import csv
import io

import pandas as pd
import streamlit as st

from core import EXAMPLES, FEATURES
from validation import InputValidationError, MAX_ROWS
from workspace_ui import display_table, num, page_header, pct

MAX_UPLOAD_MB = 10
MAX_BYTES = MAX_UPLOAD_MB * 1024 * 1024


def score_csv(engine, content):
    if len(content) > MAX_BYTES:
        raise InputValidationError("Ukuran file melebihi 10 MB.")
    reader = csv.reader(io.StringIO(content.decode("utf-8-sig"), newline=""), strict=True)
    header = next(reader, [])
    if len(set(header)) != len(header):
        raise InputValidationError("Nama kolom CSV duplikat.")
    missing = [field for field in FEATURES if field not in header]
    if missing:
        raise InputValidationError("Kolom wajib belum ada: " + ", ".join(missing))
    rows = []
    for row in reader:
        if not row:
            continue
        index = len(rows) + 1
        if index > MAX_ROWS:
            raise InputValidationError(f"Maksimal {num(MAX_ROWS)} sesi per CSV.")
        if len(row) != len(header):
            raise InputValidationError(f"Baris data {num(index)} memiliki {len(row)} kolom. Header memiliki {len(header)}.")
        rows.append(row)
    raw = pd.DataFrame(rows, columns=header)
    return engine.batch(raw)


def render_audience(engine):
    page_header("Analisis Audiens",
                "Unggah beberapa sesi, urutkan menurut skor pembelian, lalu unduh hasil untuk ditinjau.")
    st.download_button("Unduh contoh CSV", pd.DataFrame(EXAMPLES.values(), columns=FEATURES).to_csv(index=False),
                       "contoh_sesi.csv", "text/csv", on_click="ignore")
    with st.expander("Format CSV dan kolom wajib"):
        st.write(f"Gunakan UTF-8 dengan pemisah koma dan titik desimal. Maksimal {num(MAX_ROWS)} sesi dan 10 MB. "
                 "Nomor dalam pesan validasi dimulai dari baris data pertama, setelah header.")
        st.code(", ".join(FEATURES), language=None)
        st.caption("Contoh berisi tiga sesi dari dataset UCI. Pertahankan nama kolom dan ganti nilainya dengan data sesi Anda.")

    def select_file():
        file = st.session_state.get("audience_upload")
        st.session_state.pop("audience_result", None)
        st.session_state.pop("audience_error", None)
        st.session_state["audience_file"] = (
            (file.name, file.getvalue() if file.size <= MAX_BYTES else None) if file is not None else None
        )

    st.file_uploader("Unggah CSV sesi", type="csv", key="audience_upload", on_change=select_file,
                     max_upload_size=MAX_UPLOAD_MB)
    upload = st.session_state.get("audience_file")
    if upload is None:
        st.info("Unggah CSV atau coba file contoh untuk melihat prioritas audiens.")
        return
    filename, content = upload
    st.text(f"File dipilih · {filename}")
    run, clear = st.columns(2)
    submitted = run.button("Analisis CSV", type="primary", key="score_audience")
    if clear.button("Lepas file", key="clear_audience"):
        for key in ("audience_file", "audience_result", "audience_error", "audience_upload"):
            st.session_state.pop(key, None)
        st.rerun()
    if submitted:
        st.session_state.pop("audience_error", None)
        try:
            with st.spinner("Memvalidasi CSV dan menilai sesi…"):
                if content is None:
                    raise InputValidationError("Ukuran file melebihi 10 MB.")
                st.session_state["audience_result"] = score_csv(engine, content)
        except (ValueError, csv.Error) as exc:
            st.session_state["audience_error"] = str(exc)
    error = st.session_state.get("audience_error")
    if error:
        st.error(f"CSV tidak dapat dianalisis. Periksa file dan unggah kembali. {error}")
        return
    out = st.session_state.get("audience_result")
    if out is None:
        st.info("Klik Analisis CSV untuk memvalidasi dan menilai file yang dipilih.")
        return

    buy = out["Probabilitas"].ge(engine.threshold)
    st.header("Prioritas sesi")
    with st.container(key="decision"):
        st.metric("Sesi diprediksi membeli", f"{num(buy.sum())} dari {num(len(out))}")
        st.caption(f"{pct(buy.mean())} sesi mencapai ambang {pct(engine.threshold)}. "
                   f"Rata-rata skor {pct(out['Probabilitas'].mean())}. Pembelian aktual tidak diketahui dari prediksi.")
    summary = out.assign(Prioritas=buy).groupby("Persona", as_index=False).agg(
        Sesi=("Probabilitas", "size"), Prioritas=("Prioritas", "sum"), Skor=("Probabilitas", "mean"),
    ).sort_values("Sesi", ascending=False)
    with st.expander("Ringkasan per segmen"):
        display_table(summary.assign(Skor=summary["Skor"].map(pct)).rename(columns={
            "Persona": "Segmen", "Prioritas": "Mencapai ambang", "Skor": "Skor rata-rata",
        }))
    one, two = st.columns(2)
    scope = one.selectbox("Tampilkan sesi", ["Semua sesi", "Mencapai ambang", "Di bawah ambang"],
                          key="draft_audience_scope")
    segments = sorted(out["Persona"].unique())
    valid_segments = [
        segment for segment in st.session_state.get("draft_audience_segments", []) if segment in segments
    ]
    st.session_state["draft_audience_segments"] = valid_segments
    selected = two.multiselect("Filter segmen", segments, key="draft_audience_segments", placeholder="Pilih segmen")
    ordering = st.radio("Urutan skor", ["Tertinggi dulu", "Terendah dulu"], horizontal=True, key="draft_audience_order")
    view = out.sort_values("Probabilitas", ascending=ordering == "Terendah dulu", kind="stable")
    if scope != "Semua sesi":
        view = view.loc[buy if scope == "Mencapai ambang" else ~buy]
    if selected:
        view = view[view["Persona"].isin(selected)]
    st.caption(f"{num(len(view))} sesi ditampilkan. Tinjau saran dan biaya kampanye sebelum menentukan tindakan.")
    if view.empty:
        st.info("Tidak ada sesi yang cocok. Ubah filter untuk melihat hasil lain.")
    else:
        display_table(pd.DataFrame({
            "Baris CSV": view.index + 1,
            "Skor pembelian": view["Probabilitas"].map(lambda score: pct(score, 2)),
            "Prediksi": view["Prediksi"].map(lambda value: f"Diprediksi {value.lower()}"),
            "Segmen": view["Persona"],
            "Saran marketing": view["Aksi"],
        }), column_config={
            "Saran marketing": st.column_config.TextColumn("Saran marketing", width="large"),
        })
    full = out.sort_values("Probabilitas", ascending=False, kind="stable")
    st.download_button("Unduh semua hasil CSV", full.to_csv(index=False), "hasil_prediksi.csv",
                       "text/csv", on_click="ignore")
