from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from core import DEFAULT_EXAMPLE, EXAMPLES, FEATURES, LABELS, NUMERIC

APP = Path(__file__).resolve().parents[1]
TEMPLATE = pd.DataFrame(EXAMPLES.values(), columns=FEATURES).to_csv(index=False).encode()


def run_view(module, renderer):
    return AppTest.from_string(
        f"from workspace_ui import get_engine, configure_charts\n"
        f"from {module} import {renderer}\n"
        f"configure_charts()\n{renderer}(get_engine())",
        default_timeout=120,
    ).run()


def test_overview_from_repo_root(monkeypatch):
    monkeypatch.chdir(APP.parent)
    app = AppTest.from_file(str(APP / "streamlit_app.py"), default_timeout=120).run()
    assert not app.exception, [str(e) for e in app.exception]
    assert app.title[0].value == "Ringkasan"
    assert [m.value for m in app.metric] == ["12.205", "15,6%"]


def test_comparison_page():
    app = run_view("session_compare", "render_comparison")
    assert not app.metric
    app.button(key="compare_sessions").click().run()
    assert not app.exception, [str(e) for e in app.exception]
    assert len(app.metric) == 3
    assert [m.value for m in app.metric] == ["13,28%", "94,97%", "+81,69 pp"]
    assert len(app.get("download_button")) == 1

    app.checkbox(key="draft_compare_edit_A").check().run()
    assert not app.metric
    app.text_input(key="draft_compare_A_1_ProductRelated").set_value("-1")
    app.button(key="compare_sessions").click().run()
    assert not app.metric
    assert any("tidak boleh negatif" in error.value for error in app.error)


def test_session_results_require_submission_and_match_example():
    app = run_view("session_ui", "render_session")
    assert not app.metric
    assert len(app.dataframe[0].value) == len(FEATURES)
    app.selectbox(key="draft_session_example").select(list(EXAMPLES)[0]).run()
    app.button(key="analyze_session").click().run()
    assert not app.exception
    assert app.metric[0].value == "94,97%"

    app.selectbox(key="draft_session_example").select(list(EXAMPLES)[2]).run()
    assert not app.metric
    assert "berubah" in app.info[0].value
    app.button(key="analyze_session").click().run()
    assert app.metric[0].value == "0,27%"


def test_manual_session_has_no_defaults_and_uses_shared_validation():
    app = run_view("session_ui", "render_session")
    app.radio(key="draft_session_mode").set_value("Input manual").run()
    assert all(not widget.value for widget in app.text_input)
    assert all(widget.value is None for widget in app.selectbox)
    app.button(key="analyze_session").click().run()
    assert not app.metric
    assert len(app.error) == 1
    assert all(LABELS[field] in app.error[0].value for field in FEATURES)

    for field, value in EXAMPLES[DEFAULT_EXAMPLE].items():
        key = f"draft_session_{field}"
        if field in NUMERIC:
            app.text_input(key=key).set_value(str(value).replace(".", ","))
        else:
            app.selectbox(key=key).set_value(value)
    app.button(key="analyze_session").click().run()
    assert not app.exception
    assert app.metric[0].value == "13,28%"
    app.text_input(key="draft_session_ProductRelated").set_value("1,5").run()
    assert not app.metric
    app.button(key="analyze_session").click().run()
    assert "bilangan bulat" in app.error[0].value


def test_audience_upload_prioritization_and_clear():
    app = run_view("audience_ui", "render_audience")
    assert not app.metric
    app.file_uploader[0].upload("contoh.csv", TEMPLATE, "text/csv").run()
    assert not app.metric
    app.button(key="score_audience").click().run()
    assert not app.exception
    assert app.metric[0].value == "1 dari 3"
    assert app.dataframe[-1].value["Baris CSV"].tolist() == [1, 2, 3]
    assert len(app.get("download_button")) == 2

    app.selectbox(key="draft_audience_scope").select("Mencapai ambang").run()
    assert app.dataframe[-1].value["Baris CSV"].tolist() == [1]
    app.multiselect(key="draft_audience_segments").set_value(["Langsung Pergi"]).run()
    assert any("Tidak ada sesi" in message.value for message in app.info)
    app.button(key="clear_audience").click().run()
    assert not app.metric and not app.error
    assert len(app.get("download_button")) == 1


@pytest.mark.parametrize("body, message", [
    (b"PageValues\n0\n", "Kolom wajib"),
    (TEMPLATE.splitlines()[0] + b"\n", "Tidak ada baris"),
    (TEMPLATE.replace(b"109.176", b"-1"), "baris data 1"),
    (TEMPLATE.splitlines()[0] + b",PageValues\n", "duplikat"),
    (TEMPLATE + b"invalid,row\n", "Baris data 4"),
])
def test_audience_upload_errors(body, message):
    app = run_view("audience_ui", "render_audience")
    app.file_uploader[0].upload("sesi.csv", body, "text/csv").run()
    app.button(key="score_audience").click().run()
    assert not app.exception
    assert not app.metric
    assert message in app.error[0].value
