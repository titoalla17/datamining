from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1]


def test_overview_from_repo_root(monkeypatch):
    monkeypatch.chdir(APP.parent)
    app = AppTest.from_file(str(APP / "streamlit_app.py"), default_timeout=120).run()
    assert not app.exception, [str(e) for e in app.exception]


def test_comparison_page():
    # Test the same rendering function, independently of callable navigation.
    app = AppTest.from_string("from core import Engine\nfrom session_compare import render_comparison\nrender_comparison(Engine())", default_timeout=120).run()
    assert not app.exception, [str(e) for e in app.exception]
    assert len(app.metric) == 3
