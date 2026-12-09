"""Shared Streamlit presentation and read-only data access."""
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from core import CATEGORICAL, Engine, FEATURES, LABELS
from validation import COUNT_FIELDS

APP = Path(__file__).resolve().parent
INK = "#202820"
MUTED = "#505C51"
ACCENT = "#20563F"
DOWN = "#934621"
RULE = "#D7D4C9"


def configure_charts():
    @alt.theme.register("intentiq", enable=True)
    def theme():
        return alt.theme.ThemeConfig({"config": {
            "background": "transparent",
            "font": "system-ui, sans-serif",
            "view": {"stroke": None},
            "axis": {
                "labelColor": MUTED, "titleColor": INK, "gridColor": RULE,
                "labelFontSize": 12, "titleFontSize": 12, "labelLimit": 145,
            },
            "legend": {"labelColor": INK, "titleColor": INK, "labelFontSize": 12},
            "locale": {"number": {"decimal": ",", "thousands": ".", "grouping": [3], "currency": ["Rp", ""]}},
        }})


def configure_ui():
    st.html(APP / "workspace.css")
    configure_charts()


@st.cache_resource
def get_engine():
    return Engine()


@st.cache_data
def load_dataset():
    return pd.read_csv(APP / "online_shoppers_intention.csv").drop_duplicates()


@st.cache_data
def load_test():
    return pd.read_csv(APP / "model" / "test_predictions.csv", dtype={c: str for c in CATEGORICAL})


@st.cache_data
def load_persona_map():
    return pd.read_csv(APP / "model" / "persona_map.csv")


def page_header(title, description):
    st.set_page_config(page_title=f"{title} | IntentIQ")
    with st.container(key="page-title"):
        st.title(title)
    with st.container(key="page-intro"):
        st.markdown(description)


def num(value):
    return f"{int(value):,}".replace(",", ".")


def dec(value, places=2):
    return f"{value:.{places}f}".replace(".", ",")


def pct(value, places=1):
    return f"{dec(value * 100, places)}%"


def rupiah(value):
    return f"{'-' if value < 0 else ''}Rp{num(abs(value))}"


def points(value, places=2):
    return f"{value:+.{places}f}".replace(".", ",") + " pp"


def prediction(label):
    return "Diprediksi membeli" if label else "Diprediksi tidak membeli"


def value_text(field, value):
    if field in COUNT_FIELDS:
        return num(value)
    if field.endswith("_Duration"):
        return f"{str(value).replace('.', ',')} detik"
    if field == "Weekend":
        return "Ya" if str(value) == "True" else "Tidak"
    if field in CATEGORICAL:
        return str(value)
    return str(value).replace(".", ",")


def feature_table(row):
    return pd.DataFrame({
        "Fitur": [LABELS[f] for f in FEATURES],
        "Kolom CSV": FEATURES,
        "Nilai": [value_text(f, row[f]) for f in FEATURES],
    })


def display_table(data, **kwargs):
    st.dataframe(data, width="stretch", hide_index=True, **kwargs)


def persona_frame(engine):
    return pd.DataFrame(sorted(engine.personas.values(), key=lambda p: p["conversion"], reverse=True))


def contribution_view(explanation, base_rate):
    st.header("Faktor yang membentuk skor")
    st.caption(f"Titik awal model {pct(base_rate, 2)}. Tambahkan kontribusi tiap fitur dalam poin persentase "
               "untuk mendapatkan skor sesi. Metode Saabas menjelaskan prediksi model. Efek kausal tidak diukur.")
    table = explanation.assign(Poin=explanation["contribution"] * 100)
    table["Arah"] = table["Poin"].map(lambda v: "Naik" if v > 0 else "Turun" if v < 0 else "Tetap")
    top = table[["label", "Poin", "Arah"]].head(7)
    chart = alt.Chart(top).mark_bar(size=15).encode(
        y=alt.Y("label:N", title=None, sort=top["label"].tolist()),
        x=alt.X("Poin:Q", title="Kontribusi (poin persentase)"),
        color=alt.condition("datum.Poin >= 0", alt.value(ACCENT), alt.value(DOWN)),
        tooltip=[alt.Tooltip("label:N", title="Fitur"), alt.Tooltip("Poin:Q", format="+.2f"), "Arah"],
    ).properties(height=220)
    st.altair_chart(chart, width="stretch", key="contributions", theme=None)
    with st.expander("Lihat semua kontribusi"):
        display_table(table.assign(
            Nilai=[value_text(field, value) for field, value in zip(table["feature"], table["value"])],
            Kontribusi=table["Poin"].map(points),
        ).rename(columns={"label": "Fitur"})[["Fitur", "Nilai", "Kontribusi", "Arah"]])


def retain_widgets():
    # Streamlit removes widgets that are absent on a rerun; retained draft keys outlive their widgets.
    for key in list(st.session_state):
        if key.startswith("draft_"):
            st.session_state[key] = st.session_state[key]
