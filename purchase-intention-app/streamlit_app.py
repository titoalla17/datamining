"""IntentIQ entry point and page routing."""
import streamlit as st

from audience_ui import render_audience
from model_views import render_model, render_test
from session_compare import render_comparison
from session_ui import render_session
from strategy_views import render_overview, render_segments, render_strategy
from workspace_ui import configure_ui, get_engine, retain_widgets


st.set_page_config(page_title="IntentIQ", layout="wide")
retain_widgets()
configure_ui()

with st.sidebar:
    with st.container(key="studio-brand"):
        st.markdown("IntentIQ")

session_page = st.Page(lambda: render_session(get_engine()), title="Analisis Pengunjung", url_path="analisis")
audience_page = st.Page(lambda: render_audience(get_engine()), title="Analisis Audiens", url_path="batch")


def overview():
    render_overview(get_engine(), session_page, audience_page)


nav = st.navigation({
    "Workspace": [
        st.Page(overview, title="Ringkasan", url_path="ringkasan", default=True),
        session_page,
        st.Page(lambda: render_comparison(get_engine()), title="Bandingkan Sesi", url_path="bandingkan"),
        audience_page,
    ],
    "Strategi": [
        st.Page(lambda: render_segments(get_engine()), title="Segmen Pengunjung", url_path="persona"),
        st.Page(lambda: render_strategy(get_engine()), title="Simulasi Kampanye", url_path="strategi"),
    ],
    "Model": [
        st.Page(lambda: render_test(get_engine()), title="Data Uji", url_path="uji"),
        st.Page(lambda: render_model(get_engine()), title="Performa Model", url_path="performa"),
    ],
})
with st.sidebar:
    st.caption("Kelompok 3 · Praktikum Penambangan Data")
nav.run()
