from dataclasses import replace
from pathlib import Path

import pandas as pd

from finintel.config import Settings
from finintel.insights import build_insights, link_news
from finintel.pipeline import Engine
from finintel.storage import Store


def _engine(tmp_path):
    s = replace(Settings(), db_path=tmp_path / "t.db", benchmark="MKT", sentiment_backend="lexicon",
                report_dir=tmp_path / "reports", llm_provider="none")
    return Engine(s)


def test_end_to_end_sample_run(tmp_path):
    eng = _engine(tmp_path)
    summary = eng.run(sample=True)
    counts = eng.store.counts()
    assert counts["prices"] == 252 * 5
    assert counts["sentiment"] == counts["articles"] > 500
    assert summary["anomalies"] == counts["anomalies"] > 10
    assert counts["insights"] == counts["anomalies"]
    text = Path(summary["report"]).read_text()
    assert "Not investment advice" in text and "## Watchlist" in text
    # a second run adds no duplicate articles
    assert eng.ingest(sample=True)["articles_new"] == 0


def test_insights_link_news_and_tag_context(tmp_path):
    eng = _engine(tmp_path)
    eng.run(sample=True)
    items = eng.store.load_insights()
    high = [i for i in items if i.severity == "high"]
    assert high, "expected at least one high-severity insight"
    assert any("news-confirmed" in i.tags for i in high)
    assert all(i.evidence for i in high if "news-confirmed" in i.tags)
    assert any("market-wide" in i.tags for i in items)


def test_link_news_window_and_ranking():
    arts = pd.DataFrame({
        "ticker": ["A", "A", "A", "B"],
        "published": pd.to_datetime(["2026-12-10T15:00Z", "2026-12-01T15:00Z", "2026-12-11T23:00Z",
                                     "2026-12-10T15:00Z"], utc=True),
        "title": ["near and strong", "too old", "after the close", "other ticker"],
        "source": ["s"] * 4, "url": ["u"] * 4, "score": [-0.8, -0.9, -0.9, -0.9], "label": ["negative"] * 4,
    })
    ev = link_news(arts, "A", pd.Timestamp("2026-12-11"))
    assert [e["title"] for e in ev] == ["near and strong"]


def test_build_insights_no_news_case():
    an = pd.DataFrame([{"ticker": "A", "date": pd.Timestamp("2026-12-11"), "kind": "price", "score": 2.0,
                        "severity": "high", "detectors": ["zscore", "iforest"],
                        "metrics": {"ret": -0.08, "ret_z": -6.0, "excess_z": -5.5, "excess_ret": -0.07,
                                    "vol_ratio": 3.2, "market_z": 0.2}}])
    (i,) = build_insights(an, pd.DataFrame(), ["A", "B"], z_threshold=3.5)
    assert i.title == "A fell 7.7% on 3.2x its usual volume"
    assert {"down", "company-specific", "no-news", "heavy-volume"} <= set(i.tags)
    assert "market-wide" not in i.tags


def test_store_roundtrip(tmp_path):
    store = Store(tmp_path / "s.db")
    df = pd.DataFrame({"ticker": ["X"], "date": [pd.Timestamp("2026-12-11")], "open": [1.0], "high": [2.0],
                       "low": [0.5], "close": [1.5], "adj_close": [1.5], "volume": [float("nan")]})
    store.upsert_prices(df)
    out = store.load_prices(["X"])
    assert out.loc[0, "close"] == 1.5 and pd.isna(out.loc[0, "volume"])


def test_cli_demo_and_status(tmp_path, monkeypatch, capsys):
    from finintel.cli import main

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LLM_PROVIDER", "none")
    monkeypatch.setenv("FIE_SENTIMENT", "lexicon")
    assert main(["demo"]) == 0
    assert main(["status", "--db", "data/demo.db"]) == 0
    assert "anomalies" in capsys.readouterr().out
    assert main(["detect", "--db", "data/empty.db"]) == 1  # clear error, no traceback


def test_llm_disabled_without_key(monkeypatch):
    from finintel.llm import get_llm

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    assert get_llm("none") is None
    assert get_llm("gemini") is None
