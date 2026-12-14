import pytest


def test_dashboard_renders_demo(tmp_path, monkeypatch):
    pytest.importorskip("streamlit")
    pytest.importorskip("plotly")
    from dataclasses import replace

    from streamlit.testing.v1 import AppTest

    from conftest import ROOT
    from finintel.config import Settings
    from finintel.pipeline import Engine

    db = tmp_path / "d.db"
    Engine(replace(Settings(), db_path=db, benchmark="MKT", sentiment_backend="lexicon",
                   report_dir=tmp_path)).run(sample=True, use_llm=False)
    monkeypatch.setenv("FIE_DB", str(db))
    at = AppTest.from_file(str(ROOT / "dashboard" / "app.py"), default_timeout=120)
    at.run()
    assert not at.exception
    assert [m.label for m in at.metric][0] == "Last close"
