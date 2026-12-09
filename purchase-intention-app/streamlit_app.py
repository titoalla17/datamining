"""
Asisten Marketing E-Commerce (Kelompok 3, Praktikum Penambangan Data)

Supervised  : Random Forest memprediksi peluang sebuah sesi berakhir dengan pembelian.
Unsupervised: K-Means mengelompokkan sesi ke dalam 5 persona perilaku.
Keduanya dilatih dari dataset Online Shoppers Purchasing Intention (UCI) oleh train_model.py.

Jalankan dari folder proyek:
    streamlit run streamlit_app.py
"""
import csv
import io
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from core import CATEGORICAL, DEFAULT_EXAMPLE, EXAMPLES, FEATURES, LABELS, Engine, fmt_value
from session_compare import render_comparison
from validation import InputValidationError, MAX_ROWS

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "model"

st.set_page_config(page_title="Asisten Marketing E-Commerce", layout="wide")

# ------------------------------------------------------------------ gaya
INK, MUTED, LINE, ACCENT, GRID = "#101828", "#667085", "#e4e7ec", "#1f5f8b", "#eef0f3"
UP, DOWN = "#1f5f8b", "#c2562f"   # menaikkan / menurunkan peluang
# Persona diurutkan dari konversi terendah ke tertinggi -> satu gradasi warna
RAMP = ["#c3d5e4", "#97b8d3", "#6b98bf", "#3f76a4", "#1d5583"]


@alt.theme.register("dash", enable=True)
def _dash_theme():
    return alt.theme.ThemeConfig({"config": {
        "background": "transparent",
        "view": {"stroke": None},
        "font": "Inter, system-ui, sans-serif",
        "axis": {"labelColor": MUTED, "titleColor": MUTED, "titleFontWeight": 500, "titleFontSize": 11,
                 "labelFontSize": 11, "gridColor": GRID, "domainColor": LINE, "tickColor": LINE},
        "header": {"labelColor": INK, "labelFontSize": 12},
    }})


st.html("""
<style>
.block-container {padding-top: 3.6rem; padding-bottom: 3rem; max-width: 1320px;}
[class*="st-key-panel"] {background: #fff; box-shadow: 0 1px 2px rgba(16,24,40,.04);}
[class*="st-key-panel"] [data-testid="stMarkdownContainer"] p strong {font-size: .92rem; color: #101828;}

.ph {display: flex; justify-content: space-between; align-items: flex-end; gap: 16px; flex-wrap: wrap;
     padding-bottom: 14px; margin-bottom: 4px; border-bottom: 1px solid #e4e7ec;}
.ph .kick {font-size: .72rem; font-weight: 600; letter-spacing: .08em; text-transform: uppercase; color: #1f5f8b;}
.ph .ttl {font-size: 1.55rem; font-weight: 700; color: #101828; letter-spacing: -.01em; line-height: 1.25;}
.ph .chips {display: flex; gap: 6px; flex-wrap: wrap;}
.chip {font-size: .74rem; color: #344054; background: #fff; border: 1px solid #e4e7ec; border-radius: 999px;
       padding: 3px 10px; white-space: nowrap;}
.chip b {color: #101828;}

.kpis {display: grid; grid-template-columns: repeat(auto-fit, minmax(140px, 1fr)); gap: 12px;}
.kpi {background: #fff; border: 1px solid #e4e7ec; border-radius: 10px; padding: 14px 16px 12px;
      box-shadow: 0 1px 2px rgba(16,24,40,.04); position: relative; overflow: hidden;}
.kpi .lab {font-size: .74rem; font-weight: 600; color: #667085; text-transform: uppercase; letter-spacing: .05em;}
.kpi .val {font-size: 1.65rem; font-weight: 700; color: #101828; line-height: 1.2; margin-top: 4px;
           font-variant-numeric: tabular-nums; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;}
.kpi .val.sm {font-size: 1.08rem; padding: 5px 0 3px; white-space: normal; line-height: 1.3;}
.kpi .sub {font-size: .76rem; color: #667085; margin-top: 2px;}
.kpi .bar {position: absolute; left: 0; top: 0; bottom: 0; width: 4px;}
.meter {position: relative; height: 6px; background: #eef0f3; border-radius: 3px; margin: 9px 0 2px;}
.meter .fill {height: 100%; border-radius: 3px;}
.meter .tick {position: absolute; top: -3px; width: 2px; height: 12px; background: #101828;}

.tag {display: inline-block; font-size: .7rem; font-weight: 700; letter-spacing: .04em; text-transform: uppercase;
      padding: 2px 8px; border-radius: 999px;}
.tag.yes {background: #e3edf5; color: #1d5583;}
.tag.no {background: #f2f4f7; color: #475467;}
.tag.ok {background: #e7f4ec; color: #146c3a;}
.tag.bad {background: #fbeae4; color: #9a3412;}

.action {display: flex; gap: 14px; align-items: center; background: #fff; border: 1px solid #e4e7ec;
         border-left: 4px solid #1f5f8b; border-radius: 10px; padding: 12px 16px; margin-top: 12px;}
.action .lab {font-size: .72rem; font-weight: 600; text-transform: uppercase; letter-spacing: .05em; color: #1f5f8b;
              white-space: nowrap;}
.action .txt {font-size: .92rem; color: #101828;}

.swatch {display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin-right: 6px; vertical-align: 0;}
.legend {font-size: .78rem; color: #475467;}

.pcard {background: #fff; border: 1px solid #e4e7ec; border-radius: 10px; padding: 12px 14px 10px;
        border-top: 4px solid; height: 100%;}
.pcard .name {font-weight: 700; font-size: .9rem; color: #101828;}
.pcard .big {font-size: 1.5rem; font-weight: 700; font-variant-numeric: tabular-nums; color: #101828;}
.pcard .sub {font-size: .72rem; color: #667085; margin-bottom: 6px;}
.pcard table {font-size: .76rem; width: 100%; border-collapse: collapse;}
.pcard td {padding: 3px 0; border-top: 1px solid #f2f4f7; color: #475467;}
.pcard td:last-child {text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; color: #101828;}

.cmp {width: 100%; border-collapse: collapse; font-size: .86rem;}
.cmp th, .cmp td {padding: 9px 10px; border-bottom: 1px solid #f2f4f7; text-align: left;}
.cmp td.n, .cmp th.n {white-space: nowrap; text-align: right; font-variant-numeric: tabular-nums;}
.cmp th {color: #667085; font-weight: 600; font-size: .74rem; text-transform: uppercase; letter-spacing: .04em;}
.cmp tr.best td {font-weight: 700; color: #1d5583;}
</style>
""")


# ------------------------------------------------------------------ data
@st.cache_resource
def get_engine():
    return Engine()


@st.cache_data
def load_dataset():
    df = pd.read_csv(BASE_DIR / "online_shoppers_intention.csv").drop_duplicates()
    df["Revenue"] = df["Revenue"].astype(int)
    return df


@st.cache_data
def load_test():
    t = pd.read_csv(MODEL_DIR / "test_predictions.csv")
    for c in CATEGORICAL:
        t[c] = t[c].astype(str)
    return t


@st.cache_data
def load_persona_map():
    return pd.read_csv(MODEL_DIR / "persona_map.csv")


E = get_engine()
INFO = E.info
TH = E.threshold
TH_TXT = str(TH).replace(".", ",")
PERSONAS = sorted(E.personas.values(), key=lambda p: p["conversion"])
P_ORDER = [p["name"] for p in PERSONAS]
P_COLOR = dict(zip(P_ORDER, RAMP))
BAND = {"high": "Tinggi", "mid": "Menengah", "low": "Rendah"}


def pct(x, d=1):
    return f"{x * 100:.{d}f}%".replace(".", ",")


def num(n):
    return f"{int(n):,}".replace(",", ".")


def dec(x, d=3):
    return f"{x:.{d}f}".replace(".", ",")


def rupiah(x, short=False):
    if short and abs(x) >= 1e6:
        s = f"{abs(x) / 1e6:,.1f}".replace(".", ",")
        return f"{'-' if x < 0 else ''}Rp{s} jt"
    s = f"{abs(x):,.0f}".replace(",", ".")
    return f"-Rp{s}" if x < 0 else f"Rp{s}"


# ------------------------------------------------------------------ komponen
def page_head(kicker, title, chips=()):
    chip_html = "".join(f'<span class="chip">{c}</span>' for c in chips)
    st.html(f'<div class="ph"><div class="ttl" title="{kicker}">{title}</div>'
            f'<div class="chips">{chip_html}</div></div>')


def kpi(label, value, sub="", color=None, extra="", small=False):
    bar = f'<div class="bar" style="background:{color}"></div>' if color else ""
    return (f'<div class="kpi">{bar}<div class="lab">{label}</div>'
            f'<div class="val{" sm" if small else ""}">{value}</div>{extra}'
            f'<div class="sub">{sub}</div></div>')


def kpi_row(*tiles):
    st.html(f'<div class="kpis">{"".join(tiles)}</div>')


def meter(p, on):
    color = ACCENT if on else "#98a2b3"
    return (f'<div class="meter"><div class="fill" style="width:{p * 100:.1f}%;background:{color}"></div>'
            f'<div class="tick" style="left:{TH * 100:.1f}%"></div></div>')


def tag(label):
    return '<span class="tag yes">Membeli</span>' if label else '<span class="tag no">Tidak membeli</span>'


def panel(key):
    return st.container(border=True, key=f"panel_{key}")


def ptitle(text, help=None):
    st.markdown(f"**{text}**", help=help)


def session_kpis(p, label, persona):
    kpi_row(
        kpi("Peluang membeli", pct(p), f"ambang {TH_TXT}", extra=meter(p, label)),
        kpi("Prediksi", tag(label), "Random Forest", small=True),
        kpi("Persona", persona["name"], f"konversi {pct(persona['conversion'])}",
            color=P_COLOR[persona["name"]], small=True),
        kpi("Tingkat peluang", BAND[E.band(p)], "<15% · ≥ambang", small=True),
    )


def contribution_chart(exp, top=7, height=None):
    exp = exp.copy()
    head = exp.head(top).copy()
    rest = exp.iloc[top:]["contribution"].sum()
    head["teks"] = [f"{LABELS[f]} = {fmt_value(f, v)}" for f, v in zip(head.feature, head.value)]
    if abs(rest) > 0.0005:
        head = pd.concat([head, pd.DataFrame([{"teks": f"{len(exp) - top} fitur lain", "contribution": rest}])])
    head = head[["teks", "contribution"]]
    head["poin"] = head["contribution"] * 100
    head["arah"] = np.where(head["poin"] >= 0, "Menaikkan", "Menurunkan")
    head["label"] = [f"{v:+.1f}".replace(".", ",") for v in head["poin"]]
    order = head["teks"].tolist()
    lim = max(5, float(head["poin"].abs().max()) * 1.25)
    base = alt.Chart(head).encode(
        y=alt.Y("teks:N", sort=order, title=None,
                axis=alt.Axis(labelLimit=230, labelColor=INK, labelOverlap=False, labelFontSize=12, domain=False,
                              ticks=False)),
        tooltip=[alt.Tooltip("teks:N", title="Fitur"), alt.Tooltip("poin:Q", title="Poin persen", format="+.2f")])
    bars = base.mark_bar(cornerRadiusEnd=4, height=14).encode(
        x=alt.X("poin:Q", title="Pengaruh ke peluang (poin persen)", scale=alt.Scale(domain=[-lim, lim])),
        color=alt.Color("arah:N", scale=alt.Scale(domain=["Menaikkan", "Menurunkan"], range=[UP, DOWN]),
                        legend=None))
    pos = base.transform_filter("datum.poin >= 0").mark_text(align="left", dx=4, color=INK, fontSize=11).encode(
        x="poin:Q", text="label:N")
    neg = base.transform_filter("datum.poin < 0").mark_text(align="right", dx=-4, color=INK, fontSize=11).encode(
        x="poin:Q", text="label:N")
    zero = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color=INK, strokeWidth=1).encode(x="x:Q")
    return (bars + pos + neg + zero).properties(height=height or 32 * len(head) + 20)


LEGEND_HTML = (f'<div class="legend"><span class="swatch" style="background:{UP}"></span>menaikkan &nbsp;&nbsp;'
               f'<span class="swatch" style="background:{DOWN}"></span>menurunkan</div>')
EXPLAIN_HELP = ("Tree interpreter pada 700 pohon Random Forest. Peluang awal model + jumlah semua batang "
                "= peluang akhir sesi ini.")


def persona_conv_chart(height=220):
    conv = pd.DataFrame([{"Persona": p["name"], "Konversi": p["conversion"], "Porsi": p["share"],
                          "Sesi": p["size"]} for p in PERSONAS])
    conv["label"] = conv["Konversi"].map(pct)
    base = alt.Chart(conv).encode(y=alt.Y("Persona:N", sort=P_ORDER[::-1], title=None,
                                          axis=alt.Axis(labelColor=INK, labelFontSize=12, domain=False, ticks=False)))
    bars = base.mark_bar(cornerRadiusEnd=4, height=18).encode(
        x=alt.X("Konversi:Q", axis=alt.Axis(format="%"), title=None, scale=alt.Scale(domain=[0, 0.78])),
        color=alt.Color("Persona:N", scale=alt.Scale(domain=P_ORDER, range=RAMP), legend=None),
        tooltip=["Persona", alt.Tooltip("Konversi:Q", format=".1%"), alt.Tooltip("Porsi:Q", format=".1%"), "Sesi"])
    txt = base.mark_text(align="left", dx=5, color=INK, fontSize=11).encode(x="Konversi:Q", text="label:N")
    avg = alt.Chart(pd.DataFrame({"x": [INFO["positive_rate"]]})).mark_rule(
        strokeDash=[4, 4], color=MUTED).encode(x="x:Q")
    return (bars + txt + avg).properties(height=height)


def persona_share_chart(height=220):
    d = pd.DataFrame([{"Persona": p["name"], "Porsi": p["share"]} for p in PERSONAS])
    d["label"] = d["Porsi"].map(lambda v: pct(v, 0))
    base = alt.Chart(d).encode(theta=alt.Theta("Porsi:Q", stack=True))
    arc = base.mark_arc(innerRadius=58, outerRadius=92, stroke="#fff", strokeWidth=2).encode(
        color=alt.Color("Persona:N", scale=alt.Scale(domain=P_ORDER, range=RAMP), sort=P_ORDER,
                        legend=alt.Legend(title=None, orient="right", labelColor=INK, labelFontSize=12,
                                          symbolType="square")),
        order=alt.Order("Persona:N", sort="ascending"),
        tooltip=["Persona", alt.Tooltip("Porsi:Q", format=".1%")])
    return arc.properties(height=height)


def month_chart(height=230):
    df = load_dataset()
    months = E.options["Month"]
    conv = df.groupby("Month").agg(Konversi=("Revenue", "mean"), Sesi=("Revenue", "size")).reindex(
        months).reset_index()
    b = alt.Chart(conv).encode(x=alt.X("Month:N", sort=months, title=None, axis=alt.Axis(labelAngle=0)))
    return (b.mark_bar(color=ACCENT, cornerRadiusEnd=4, width=24).encode(
        y=alt.Y("Konversi:Q", axis=alt.Axis(format="%"), title=None),
        tooltip=["Month", alt.Tooltip("Konversi:Q", format=".1%"), "Sesi"])
        + b.mark_text(dy=-8, color=INK, fontSize=11).encode(y="Konversi:Q", text=alt.Text("Konversi:Q", format=".0%"))
    ).properties(height=height)


def importance_chart(top=8, height=240):
    imp = pd.DataFrame(list(INFO["feature_importance"].items()), columns=["f", "Importance"]).head(top)
    imp["Fitur"] = imp["f"].map(LABELS)
    imp["label"] = imp["Importance"].map(pct)
    b = alt.Chart(imp).encode(y=alt.Y("Fitur:N", sort="-x", title=None,
                                      axis=alt.Axis(labelLimit=220, labelColor=INK, domain=False, ticks=False)))
    return (b.mark_bar(color=ACCENT, cornerRadiusEnd=4, height=14).encode(
        x=alt.X("Importance:Q", axis=alt.Axis(format="%"), title=None),
        tooltip=["Fitur", alt.Tooltip("Importance:Q", format=".1%")])
        + b.mark_text(align="left", dx=4, color=INK, fontSize=11).encode(x="Importance:Q", text="label:N")
    ).properties(height=height)


# ================================================================== ringkasan
def page_overview():
    m = INFO["test_metrics"]
    df = load_dataset()
    page_head("Dashboard", "Ringkasan",
              [f"Data <b>UCI Online Shoppers</b>", f"Random Forest · K-Means k={INFO['kmeans']['k']}"])
    top = max(PERSONAS, key=lambda p: p["conversion"])
    kpi_row(
        kpi("Total sesi", num(len(df)), f"{num(INFO['n_train'])} latih · {num(INFO['n_test'])} uji"),
        kpi("Konversi rata-rata", pct(INFO["positive_rate"]), "sesi berakhir membeli"),
        kpi("PR-AUC", dec(m["pr_auc"]), "metrik utama"),
        kpi("ROC-AUC", dec(m["roc_auc"]), "data uji"),
        kpi("Recall pembeli", pct(m["recall"]), f"{num(m['confusion_matrix']['tp'])} tertangkap"),
        kpi("Persona terbaik", top["name"], f"konversi {pct(top['conversion'])}", color=P_COLOR[top["name"]],
            small=True),
    )
    st.write("")
    c1, c2 = st.columns([3, 2], gap="medium")
    with c1, panel("ov_conv"):
        ptitle("Konversi per persona", help="Garis putus-putus = konversi rata-rata seluruh data.")
        st.altair_chart(persona_conv_chart(), width="stretch")
    with c2, panel("ov_share"):
        ptitle("Komposisi sesi")
        st.altair_chart(persona_share_chart(), width="stretch")

    c1, c2 = st.columns([3, 2], gap="medium")
    with c1, panel("ov_month"):
        ptitle("Konversi per bulan", help="Dataset tidak memuat sesi Januari dan April.")
        st.altair_chart(month_chart(), width="stretch")
    with c2, panel("ov_imp"):
        ptitle("Fitur paling berpengaruh")
        st.altair_chart(importance_chart(top=6, height=230), width="stretch")


# ================================================================== analisis sesi
def page_session():
    page_head("Prediksi · Persona · Aksi", "Analisis Sesi")
    st.caption("Gunakan data analytics yang tersedia saat analisis. Model bukan pelacakan real-time Shopee/Tokopedia dan skor bukan jaminan pembelian.")

    # Streamlit menghapus state widget saat pindah halaman, jadi nilai form disimpan terpisah
    if "saved" not in st.session_state:
        st.session_state["saved"] = dict(EXAMPLES[DEFAULT_EXAMPLE])
    for f in FEATURES:
        if f not in st.session_state:
            st.session_state[f] = st.session_state["saved"][f]

    def load_example():
        name = st.session_state.get("example")
        if name:
            st.session_state.update(EXAMPLES[name])

    st.segmented_control("Contoh sesi nyata", list(EXAMPLES), key="example", on_change=load_example)

    left, right = st.columns([4, 8], gap="medium")
    with left, panel("form"):
        tab1, tab2, tab3 = st.tabs(["Halaman", "Analytics", "Konteks"])
        with tab1:
            a, b = st.columns(2)
            a.number_input("Hlm. produk", 0, 1000, step=1, key="ProductRelated")
            b.number_input("Durasi produk (dtk)", 0.0, 100000.0, step=30.0, key="ProductRelated_Duration")
            a.number_input("Hlm. akun", 0, 100, step=1, key="Administrative")
            b.number_input("Durasi akun (dtk)", 0.0, 10000.0, step=10.0, key="Administrative_Duration")
            a.number_input("Hlm. informasi", 0, 100, step=1, key="Informational")
            b.number_input("Durasi info (dtk)", 0.0, 10000.0, step=10.0, key="Informational_Duration")
        with tab2:
            st.number_input("Page value", 0.0, 500.0, step=1.0, key="PageValues",
                            help="Nilai rata-rata halaman yang biasanya mendahului transaksi. Fitur paling berpengaruh.")
            a, b = st.columns(2)
            a.number_input("Exit rate", 0.0, 0.2, step=0.005, format="%.4f", key="ExitRates")
            b.number_input("Bounce rate", 0.0, 0.2, step=0.005, format="%.4f", key="BounceRates")
            st.selectbox("Kedekatan hari spesial", [0.0, 0.2, 0.4, 0.6, 0.8, 1.0], key="SpecialDay")
        with tab3:
            a, b = st.columns(2)
            a.selectbox("Bulan", E.options["Month"], key="Month")
            b.selectbox("Pengunjung", E.options["VisitorType"], key="VisitorType",
                        format_func=lambda v: {"New_Visitor": "Baru", "Returning_Visitor": "Lama",
                                               "Other": "Lainnya"}[v])
            a.selectbox("Akhir pekan", ["False", "True"], key="Weekend",
                        format_func=lambda v: "Ya" if v == "True" else "Tidak")
            b.selectbox("Sumber trafik", E.options["TrafficType"], key="TrafficType")
            c1, c2, c3 = st.columns(3)
            c1.selectbox("OS", E.options["OperatingSystems"], key="OperatingSystems")
            c2.selectbox("Browser", E.options["Browser"], key="Browser")
            c3.selectbox("Region", E.options["Region"], key="Region")

    data = {f: st.session_state[f] for f in FEATURES}
    st.session_state["saved"] = dict(data)
    try:
        r = E.analyze(data)
    except InputValidationError as exc:
        st.error(str(exc))
        return
    with right:
        session_kpis(r["probability"], r["label"], r["persona"])
        st.html(f'<div class="action"><div class="lab">Aksi disarankan</div><div class="txt">{r["action"]}</div></div>')
    st.write("")
    c1, c2 = st.columns([3, 2], gap="medium")
    with c1, panel("why"):
        ptitle("Kenapa model menilai begitu?", help=EXPLAIN_HELP + f" Peluang awal: {pct(r['base_rate'])}.")
        st.html(LEGEND_HTML)
        st.altair_chart(contribution_chart(r["explanation"], top=6), width="stretch")
    with c2, panel("whatif"):
        ptitle("Bagaimana jika…?", help="Ubah satu fitur, fitur lain tetap. Titik hitam = sesi ini, "
                                        "garis putus-putus = ambang keputusan.")
        num_opts = ["PageValues", "ExitRates", "ProductRelated", "ProductRelated_Duration",
                    "BounceRates", "Administrative", "Administrative_Duration"]
        feat = st.selectbox("Fitur", num_opts, format_func=lambda f: LABELS[f], label_visibility="collapsed")
        df_one = E.frame(data)
        curve = E.sensitivity(df_one, feat)
        cur = float(df_one.iloc[0][feat])
        line = alt.Chart(curve).mark_line(color=ACCENT, strokeWidth=2).encode(
            x=alt.X(f"{feat}:Q", title=LABELS[feat]),
            y=alt.Y("Probabilitas:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%"), title=None),
            tooltip=[alt.Tooltip(f"{feat}:Q", title=LABELS[feat], format=",.3f"),
                     alt.Tooltip("Probabilitas:Q", format=".1%")])
        rule = alt.Chart(pd.DataFrame({"y": [TH]})).mark_rule(strokeDash=[4, 4], color=MUTED).encode(y="y:Q")
        dot = alt.Chart(pd.DataFrame({feat: [cur], "Probabilitas": [r["probability"]]})).mark_point(
            filled=True, size=90, color=INK, stroke="#fff", strokeWidth=2).encode(x=f"{feat}:Q", y="Probabilitas:Q")
        st.altair_chart((line + rule + dot).properties(height=200), width="stretch")
        above = curve[curve.Probabilitas >= TH]
        if r["label"] == 0 and not above.empty:
            need = above[feat].iloc[0] if above[feat].iloc[0] > cur else above[feat].iloc[-1]
            st.caption(f"Lewat ambang di ≈ **{fmt_value(feat, need)}**")
        elif r["label"] == 0:
            st.caption("Fitur ini saja tidak cukup untuk lewat ambang.")


# ================================================================== batch
def page_batch():
    page_head("Prediksi massal", "Prediksi Batch")

    c1, c2 = st.columns([4, 1], vertical_alignment="bottom")
    file = c1.file_uploader("Unggah CSV sesi (format kolom sama dengan dataset)", type="csv")
    template = pd.DataFrame(list(EXAMPLES.values()))
    c2.download_button("Template CSV", template.to_csv(index=False).encode(), "contoh_sesi.csv", "text/csv",
                       icon=":material/download:", width="stretch")
    if file is None:
        st.info("Unggah file CSV untuk memulai — misalnya `online_shoppers_intention.csv`.", icon=":material/upload:")
        return
    try:
        if file.size > 10 * 1024 * 1024:
            raise InputValidationError("Ukuran CSV maksimum 10 MB.")
        # Check before pandas disambiguates duplicate headers automatically.
        header = next(csv.reader(io.StringIO(file.getvalue().decode("utf-8-sig"))), [])
        if len(set(header)) != len(header):
            raise InputValidationError("Nama kolom CSV duplikat.")
        file.seek(0)
        raw = pd.read_csv(file, nrows=MAX_ROWS + 1)
    except (ValueError, TypeError, UnicodeError, csv.Error) as exc:
        st.error(f"CSV tidak valid: {exc}")
        return
    missing = [c for c in FEATURES if c not in raw.columns]
    if missing:
        st.error("Kolom tidak ditemukan: " + ", ".join(missing))
        return
    if raw.empty:
        st.warning("File berisi header saja, tanpa baris data.")
        return
    try:
        out = E.batch(raw)
    except InputValidationError as exc:
        st.error(str(exc))
        return

    n, buy = len(out), int((out["Prediksi"] == "Membeli").sum())
    top_p = out["Persona"].value_counts().idxmax()
    kpi_row(
        kpi("Sesi diproses", num(n)),
        kpi("Diprediksi membeli", num(buy), f"{pct(buy / n)} dari total"),
        kpi("Rata-rata peluang", pct(out["Probabilitas"].mean())),
        kpi("Persona dominan", top_p, f"{pct((out['Persona'] == top_p).mean())} sesi", color=P_COLOR[top_p],
            small=True),
    )
    st.write("")
    summary = (out.groupby("Persona").agg(Sesi=("Probabilitas", "size"),
                                         Membeli=("Prediksi", lambda s: int((s == "Membeli").sum())),
                                         Peluang=("Probabilitas", "mean"))
               .reindex([p for p in P_ORDER if p in set(out["Persona"])]).reset_index())
    c1, c2 = st.columns([2, 3], gap="medium")
    with c1, panel("b_sum"):
        ptitle("Sesi per persona")
        ch = alt.Chart(summary).encode(y=alt.Y("Persona:N", sort=P_ORDER[::-1], title=None,
                                               axis=alt.Axis(labelColor=INK, domain=False, ticks=False)))
        st.altair_chart((ch.mark_bar(cornerRadiusEnd=4, height=16).encode(
            x=alt.X("Sesi:Q", title=None),
            color=alt.Color("Persona:N", scale=alt.Scale(domain=P_ORDER, range=RAMP), legend=None),
            tooltip=["Persona", "Sesi", "Membeli", alt.Tooltip("Peluang:Q", format=".1%")])
            + ch.mark_text(align="left", dx=4, color=INK, fontSize=11).encode(x="Sesi:Q", text="Sesi:Q")
        ).properties(height=210), width="stretch")
    with c2, panel("b_tbl"):
        ptitle("Ringkasan per persona")
        st.dataframe(summary, hide_index=True, width="stretch",
                     column_config={"Peluang": st.column_config.ProgressColumn(
                         "Rata-rata peluang", min_value=0.0, max_value=1.0, format="percent"),
                         "Membeli": "Diprediksi membeli"})

    show = out.sort_values("Probabilitas", ascending=False)
    with panel("b_rows"):
        h1, h2 = st.columns([4, 1], vertical_alignment="center")
        with h1:
            ptitle("Detail per sesi")
        buf = io.StringIO()
        show.to_csv(buf, index=False)
        h2.download_button("Unduh hasil", buf.getvalue().encode(), "hasil_prediksi.csv", "text/csv",
                           type="primary", icon=":material/download:", width="stretch")
        st.dataframe(show, hide_index=True, width="stretch", height=380,
                     column_config={"Probabilitas": st.column_config.ProgressColumn(
                         "Peluang", min_value=0.0, max_value=1.0, format="percent"),
                         "Aksi": st.column_config.TextColumn("Aksi", width="large")})


# ================================================================== persona
def page_persona():
    page_head("Unsupervised learning", "Persona Pengunjung",
              [f"K-Means <b>k = {INFO['kmeans']['k']}</b>", f"<b>{num(INFO['n_train'])}</b> sesi latih",
               "9 fitur perilaku"])

    cols = st.columns(len(PERSONAS), gap="small")
    for col, p in zip(cols, PERSONAS):
        m = p["median"]
        col.html(f"""
<div class="pcard" style="border-top-color:{P_COLOR[p['name']]}" title="{p['description']}">
  <div class="name">{p['name']}</div>
  <div class="big">{pct(p['conversion'])}</div>
  <div class="sub">konversi · {pct(p['share'])} sesi</div>
  <table>
    <tr><td>Hlm. produk</td><td>{m['ProductRelated']:.0f}</td></tr>
    <tr><td>Durasi produk</td><td>{fmt_value('ProductRelated_Duration', m['ProductRelated_Duration']).replace(' ', '&nbsp;')}</td></tr>
    <tr><td>Exit rate</td><td>{dec(m['ExitRates'])}</td></tr>
    <tr><td>Page value</td><td>{dec(m['PageValues'], 1)}</td></tr>
  </table>
</div>""")
    st.caption("Nilai median per persona. Arahkan kursor ke kartu untuk deskripsi.")

    c1, c2 = st.columns([2, 3], gap="medium")
    with c1, panel("p_conv"):
        ptitle("Konversi per persona", help="Label pembelian tidak dipakai saat clustering; konversi dihitung "
                                           "sesudahnya. Garis putus-putus = rata-rata seluruh data.")
        st.altair_chart(persona_conv_chart(height=250), width="stretch")
    with c2, panel("p_map"):
        ptitle("Peta perilaku (PCA)", help="Proyeksi PCA 2 dimensi dari 2.500 sesi latih. Tiap panel menyorot "
                                          "satu persona.")
        pm = load_persona_map()
        frames = []
        for name in P_ORDER:
            f = pm.copy()
            f["Panel"] = name
            f["Sorot"] = np.where(f["Persona"] == name, name, "lainnya")
            frames.append(f)
        big = pd.concat(frames, ignore_index=True)
        big["urut"] = (big["Sorot"] != "lainnya").astype(int)
        scatter = alt.Chart(big).mark_circle(size=10, opacity=0.75).encode(
            x=alt.X("PC1:Q", title=None, axis=alt.Axis(labels=False, ticks=False, grid=False)),
            y=alt.Y("PC2:Q", title=None, axis=alt.Axis(labels=False, ticks=False, grid=False)),
            color=alt.Color("Sorot:N", scale=alt.Scale(domain=["lainnya"] + P_ORDER, range=["#e4e7ec"] + RAMP),
                            legend=None),
            order=alt.Order("urut:Q"),
        ).properties(width=135, height=135).facet(
            facet=alt.Facet("Panel:N", sort=P_ORDER, title=None, header=alt.Header(labelFontWeight="bold")),
            columns=3)
        st.altair_chart(scatter)

    with st.expander("Kenapa k = 5?", icon=":material/help:"):
        ks = pd.DataFrame(INFO["kmeans"]["search"])
        ks["dipilih"] = ks["k"] == INFO["kmeans"]["k"]
        c1, c2 = st.columns(2)
        for col, field, title in [(c1, "inertia", "Inertia (elbow)"), (c2, "silhouette", "Silhouette")]:
            ln = alt.Chart(ks).mark_line(color=ACCENT, strokeWidth=2).encode(
                x=alt.X("k:O", title="k", axis=alt.Axis(labelAngle=0)),
                y=alt.Y(f"{field}:Q", title=title, scale=alt.Scale(zero=False)))
            pt = alt.Chart(ks).mark_point(filled=True, size=70).encode(
                x="k:O", y=f"{field}:Q",
                color=alt.condition("datum.dipilih", alt.value(INK), alt.value(ACCENT)),
                tooltip=["k", alt.Tooltip(f"{field}:Q", format=",.3f")])
            col.altair_chart((ln + pt).properties(height=190), width="stretch")
        st.caption("k = 3 punya silhouette tertinggi (0,40) tapi terlalu kasar untuk strategi. k = 5 (0,37) "
                   "memberi persona yang bisa dijelaskan dengan konversi 0,5%–66%.")


# ================================================================== strategi
def page_strategy():
    page_head("Dari prediksi ke keputusan", "Simulasi Strategi Promo",
              [f"<b>{num(INFO['n_test'])}</b> sesi data uji"])
    t = load_test()
    c1, c2, _ = st.columns([1, 1, 1])
    cost = c1.number_input("Biaya promo / sesi (Rp)", 0, 1_000_000, 5_000, step=1_000)
    gain = c2.number_input("Untung / pembeli (Rp)", 0, 10_000_000, 60_000, step=5_000,
                           help="Profit = pembeli ditarget × untung − sesi ditarget × biaya. "
                                "Asumsi: promo tidak mengubah perilaku.")

    ths = np.round(np.arange(0.02, 0.99, 0.01), 2)
    y, pr = t["Revenue"].values, t["Probabilitas"].values
    rows = []
    for th in ths:
        tgt = pr >= th
        tp = int((tgt & (y == 1)).sum())
        rows.append({"Ambang": th, "Ditarget": int(tgt.sum()), "Pembeli": tp, "Profit": tp * gain - tgt.sum() * cost})
    curve = pd.DataFrame(rows)
    best = curve.loc[curve.Profit.idxmax()]
    at_model = curve.loc[(curve.Ambang - TH).abs().idxmin()]
    all_tp = int(y.sum())
    all_profit = all_tp * gain - len(y) * cost

    kpi_row(
        kpi("Ambang optimal", dec(best.Ambang, 2), f"impas teoretis {dec(cost / gain if gain else 1, 2)}"),
        kpi("Profit maksimum", rupiah(best.Profit, short=True), f"vs {rupiah(all_profit, short=True)} promo ke semua"),
        kpi("Sesi diberi promo", num(best.Ditarget), f"{pct(best.Ditarget / len(y))} dari data uji"),
        kpi("Pembeli terjangkau", num(best.Pembeli), f"{pct(best.Pembeli / all_tp, 0)} dari {num(all_tp)} pembeli"),
    )
    st.write("")

    c1, c2 = st.columns([3, 2], gap="medium")
    with c1, panel("s_curve"):
        ptitle("Profit per ambang promo")
        line = alt.Chart(curve).mark_line(color=ACCENT, strokeWidth=2).encode(
            x=alt.X("Ambang:Q", title="Ambang peluang",
                    axis=alt.Axis(values=[round(v, 1) for v in np.arange(0, 1.01, 0.1)], format=".1f")),
            y=alt.Y("Profit:Q", title=None,
                    axis=alt.Axis(labelExpr="'Rp' + format(datum.value / 1e6, ',.1f') + ' jt'")),
            tooltip=[alt.Tooltip("Ambang:Q", format=".2f"), "Ditarget", "Pembeli",
                     alt.Tooltip("Profit:Q", format=",.0f")])
        marks = pd.DataFrame([{"Ambang": best.Ambang, "Profit": best.Profit, "t": "optimal"},
                              {"Ambang": at_model.Ambang, "Profit": at_model.Profit, "t": f"ambang model"}])
        pts = alt.Chart(marks).mark_point(filled=True, size=80, color=INK, stroke="#fff", strokeWidth=2).encode(
            x="Ambang:Q", y="Profit:Q")
        lbl = alt.Chart(marks).mark_text(align="left", dx=8, dy=-8, color=INK, fontSize=11).encode(
            x="Ambang:Q", y="Profit:Q", text="t:N")
        zero = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color=LINE).encode(y="y:Q")
        st.altair_chart((zero + line + pts + lbl).properties(height=260), width="stretch")
    with c2, panel("s_cmp"):
        ptitle("Perbandingan strategi")

        def row(name, n_t, tp, prof, cls=""):
            return (f'<tr class="{cls}"><td>{name}</td><td class="n">{num(n_t)}</td>'
                    f'<td class="n">{num(tp)}</td><td class="n">{rupiah(prof, short=True)}</td></tr>')
        st.html('<table class="cmp"><tr><th>Strategi</th><th class="n">Promo</th><th class="n">Pembeli</th>'
                '<th class="n">Profit</th></tr>'
                + row(f"Model · {dec(best.Ambang, 2)} (optimal)", int(best.Ditarget), int(best.Pembeli), best.Profit,
                      "best")
                + row(f"Model · {TH_TXT}", int(at_model.Ditarget), int(at_model.Pembeli), at_model.Profit)
                + row("Promo ke semua", len(y), all_tp, all_profit)
                + "</table>")

    with panel("s_who"):
        h1, h2 = st.columns([2, 3], vertical_alignment="center")
        with h1:
            ptitle("Siapa yang kena promo?")
        th_pick = h2.slider("Ambang", 0.02, 0.95, float(best.Ambang), 0.01, label_visibility="collapsed")
        tgt = t[t["Probabilitas"] >= th_pick]
        if tgt.empty:
            st.info("Tidak ada sesi di atas ambang ini.")
            return
        by = (tgt.groupby("Persona").agg(Ditarget=("Revenue", "size"), Pembeli=("Revenue", "sum"))
              .reindex([p for p in P_ORDER if p in set(tgt.Persona)]).reset_index())
        by["Promo terbuang"] = by["Ditarget"] - by["Pembeli"]
        by["Ketepatan"] = by["Pembeli"] / by["Ditarget"]
        st.dataframe(by, hide_index=True, width="stretch",
                     column_config={"Ketepatan": st.column_config.ProgressColumn(
                         "Ketepatan", min_value=0.0, max_value=1.0, format="percent")})


# ================================================================== data test
def page_test():
    page_head("Bukti dari dataset", "Uji dengan Data Test", ["20% data yang disisihkan sejak awal"])
    t = load_test()
    pred = (t["Probabilitas"] >= TH).astype(int)
    t = t.assign(Prediksi=pred)
    t["Hasil"] = np.select(
        [(pred == 1) & (t.Revenue == 1), (pred == 0) & (t.Revenue == 0), (pred == 1) & (t.Revenue == 0)],
        ["Pembeli tertangkap", "Bukan pembeli, benar", "Salah alarm"], "Pembeli terlewat")
    cats = ["Pembeli tertangkap", "Pembeli terlewat", "Salah alarm", "Bukan pembeli, benar"]
    counts = t["Hasil"].value_counts()

    c1, c2 = st.columns([3, 1], vertical_alignment="bottom")
    pick = c1.segmented_control("Jenis hasil", ["Semua"] + cats, default="Semua",
                                format_func=lambda c: f"{c} ({counts.get(c, 0) if c != 'Semua' else len(t)})")
    pers = c2.selectbox("Persona", ["Semua persona"] + P_ORDER)
    sub = t if pick in (None, "Semua") else t[t["Hasil"] == pick]
    if pers != "Semua persona":
        sub = sub[sub["Persona"] == pers]
    if sub.empty:
        st.info("Tidak ada sesi dengan kombinasi filter ini.")
        return
    sub = sub.reset_index(drop=True)

    nkey = f"n_{pick}_{pers}"
    if nkey not in st.session_state:
        st.session_state[nkey] = 1
    a, b, _ = st.columns([2, 1, 4], vertical_alignment="bottom")
    if b.button("Acak", icon=":material/shuffle:", width="stretch"):
        st.session_state[nkey] = int(np.random.randint(len(sub))) + 1
    st.session_state[nkey] = min(st.session_state[nkey], len(sub))
    i = a.number_input(f"Sesi ke- (dari {num(len(sub))})", 1, len(sub), key=nkey) - 1
    s = sub.iloc[i]

    p = float(s["Probabilitas"])
    correct = bool(s["Prediksi"] == s["Revenue"])
    actual = tag(int(s["Revenue"]))
    verdict = '<span class="tag ok">Benar</span>' if correct else '<span class="tag bad">Salah</span>'
    kpi_row(
        kpi("Peluang membeli", pct(p), f"ambang {TH_TXT}", extra=meter(p, int(s["Prediksi"]))),
        kpi("Prediksi model", tag(int(s["Prediksi"])), "Random Forest", small=True),
        kpi("Kenyataan", actual, f"baris {int(s['row_id'])}", small=True),
        kpi("Hasil", verdict, s["Hasil"], small=True),
        kpi("Persona", s["Persona"], "K-Means", color=P_COLOR[s["Persona"]], small=True),
    )
    st.write("")
    left, right = st.columns([3, 2], gap="medium")
    with left, panel("t_why"):
        exp = E.explain(E.frame(s[FEATURES].to_dict()))
        ptitle("Alasan model", help=EXPLAIN_HELP + f" Peluang awal: {pct(exp.attrs['bias'])}.")
        st.html(LEGEND_HTML)
        st.altair_chart(contribution_chart(exp), width="stretch")
    with right, panel("t_row"):
        ptitle("Isi sesi")
        tbl = pd.DataFrame({"Fitur": [LABELS[f] for f in FEATURES],
                            "Nilai": [fmt_value(f, s[f]) for f in FEATURES]})
        st.dataframe(tbl, hide_index=True, width="stretch", height=360)


# ================================================================== performa
def page_model():
    page_head("Supervised learning", "Performa Model",
              ["Random Forest <b>700 pohon</b>", "max_depth 8", f"ambang <b>{TH_TXT}</b>",
               f"<b>{num(INFO['n_test'])}</b> sesi uji"])
    m = INFO["test_metrics"]
    kpi_row(*[kpi(k, dec(v), s) for k, v, s in [
        ("PR-AUC", m["pr_auc"], "metrik utama"), ("ROC-AUC", m["roc_auc"], ""),
        ("Recall", m["recall"], "pembeli tertangkap"), ("Precision", m["precision"], "prediksi membeli tepat"),
        ("F1", m["f1"], ""), ("Akurasi", m["accuracy"], "kurang informatif")]])
    st.write("")

    c1, c2 = st.columns(2, gap="medium")
    with c1, panel("m_cm"):
        ptitle("Confusion matrix")
        cm = m["confusion_matrix"]
        cmd = pd.DataFrame([
            {"Aktual": "Tidak membeli", "Prediksi": "Tidak membeli", "n": cm["tn"]},
            {"Aktual": "Tidak membeli", "Prediksi": "Membeli", "n": cm["fp"]},
            {"Aktual": "Membeli", "Prediksi": "Tidak membeli", "n": cm["fn"]},
            {"Aktual": "Membeli", "Prediksi": "Membeli", "n": cm["tp"]}])
        order = ["Tidak membeli", "Membeli"]
        base = alt.Chart(cmd).encode(
            x=alt.X("Prediksi:N", sort=order, axis=alt.Axis(labelAngle=0, orient="top", labelColor=INK)),
            y=alt.Y("Aktual:N", sort=order, axis=alt.Axis(labelColor=INK)))
        heat = base.mark_rect(stroke="#fff", strokeWidth=2, cornerRadius=4).encode(
            color=alt.Color("n:Q", scale=alt.Scale(range=["#e6eef5", "#1d5583"], type="log"), legend=None),
            tooltip=["Aktual", "Prediksi", "n"])
        txt = base.mark_text(fontSize=18, fontWeight="bold").encode(
            text="n:Q", color=alt.condition("datum.n > 500", alt.value("#fff"), alt.value(INK)))
        st.altair_chart((heat + txt).properties(height=230), width="stretch")
    with c2, panel("m_imp"):
        ptitle("Feature importance")
        st.altair_chart(importance_chart(), width="stretch")

    c1, c2 = st.columns(2, gap="medium")
    roc = pd.DataFrame(INFO["curves"]["roc"])
    prc = pd.DataFrame(INFO["curves"]["pr"])
    with c1, panel("m_roc"):
        ptitle(f"Kurva ROC · AUC {dec(m['roc_auc'])}")
        diag = alt.Chart(pd.DataFrame({"a": [0, 1]})).mark_line(strokeDash=[4, 4], color=MUTED).encode(
            x="a:Q", y="a:Q")
        st.altair_chart((diag + alt.Chart(roc).mark_line(color=ACCENT, strokeWidth=2).encode(
            x=alt.X("fpr:Q", title="False positive rate"), y=alt.Y("tpr:Q", title="True positive rate"),
            tooltip=[alt.Tooltip("fpr:Q", format=".3f"), alt.Tooltip("tpr:Q", format=".3f")]))
            .properties(height=250), width="stretch")
    with c2, panel("m_pr"):
        ptitle(f"Kurva Precision-Recall · AP {dec(m['pr_auc'])}",
               help="Garis putus-putus = precision model acak (proporsi pembeli).")
        basel = alt.Chart(pd.DataFrame({"y": [INFO["positive_rate"]]})).mark_rule(
            strokeDash=[4, 4], color=MUTED).encode(y="y:Q")
        st.altair_chart((basel + alt.Chart(prc).mark_line(color=ACCENT, strokeWidth=2).encode(
            x=alt.X("recall:Q", title="Recall"),
            y=alt.Y("precision:Q", title="Precision", scale=alt.Scale(domain=[0, 1])),
            tooltip=[alt.Tooltip("recall:Q", format=".3f"), alt.Tooltip("precision:Q", format=".3f")]))
            .properties(height=250), width="stretch")


def page_comparison():
    render_comparison(E)


# ------------------------------------------------------------------ navigasi
pages = {
    "": [st.Page(page_overview, title="Ringkasan", url_path="ringkasan", icon=":material/dashboard:",
                 default=True)],
    "Gunakan": [
        st.Page(page_session, title="Analisis Sesi", url_path="analisis", icon=":material/person_search:"),
        st.Page(page_comparison, title="Bandingkan Sesi", url_path="bandingkan"),
        st.Page(page_batch, title="Prediksi Batch", url_path="batch", icon=":material/table_view:"),
        st.Page(page_strategy, title="Simulasi Strategi", url_path="strategi", icon=":material/trending_up:"),
    ],
    "Pahami model": [
        st.Page(page_persona, title="Persona", url_path="persona", icon=":material/groups:"),
        st.Page(page_test, title="Uji Data Test", url_path="uji", icon=":material/fact_check:"),
        st.Page(page_model, title="Performa Model", url_path="performa", icon=":material/monitoring:"),
    ],
}
with st.sidebar:
    st.markdown("### :material/storefront: Marketing AI")
    st.caption("Kelompok 3 · Praktikum Penambangan Data")
nav = st.navigation(pages)
with st.sidebar:
    st.caption("Data: UCI Online Shoppers Purchasing Intention")
nav.run()
