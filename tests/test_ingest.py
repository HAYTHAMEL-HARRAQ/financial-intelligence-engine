from datetime import datetime, timezone

import numpy as np
import pandas as pd

from conftest import FIXTURES
from finintel.ingest.news import fetch_news, parse_gdelt, parse_rss
from finintel.ingest.prices import normalize_download


def test_parse_yahoo_rss_skips_empty_titles():
    arts = parse_rss((FIXTURES / "yahoo.xml").read_bytes(), "acme", "yahoo")
    assert [a.title for a in arts] == ["Acme Corp beats estimates as cloud revenue jumps",
                                      "Acme Corp faces lawsuit over data practices"]
    assert arts[0].ticker == "ACME"
    assert arts[0].published == datetime(2026, 12, 10, 21, 30, tzinfo=timezone.utc)
    assert "above expectations" in arts[0].summary


def test_parse_google_rss_splits_publisher():
    (a,) = parse_rss((FIXTURES / "google.xml").read_bytes(), "ACME", "google")
    assert a.title == "Acme shares tumble after guidance cut"
    assert a.source == "Example Times"
    assert a.summary == ""


def test_parse_gdelt_drops_bad_dates():
    import json

    arts = parse_gdelt(json.loads((FIXTURES / "gdelt.json").read_text()), "ACME")
    assert len(arts) == 1
    assert arts[0].source == "wire.example.net"
    assert arts[0].published == datetime(2026, 12, 8, 9, 15, tzinfo=timezone.utc)


def test_fetch_news_survives_failing_source_and_dedupes(monkeypatch):
    from finintel.ingest import news

    good = parse_rss((FIXTURES / "yahoo.xml").read_bytes(), "ACME", "yahoo")
    for a in good:  # make them recent so the cutoff keeps them
        a.published = datetime.now(timezone.utc)

    def boom(*_):
        raise ConnectionError("offline")

    monkeypatch.setitem(news.SOURCES, "yahoo", lambda *_: good)
    monkeypatch.setitem(news.SOURCES, "google", lambda *_: list(good))  # same headlines again
    monkeypatch.setitem(news.SOURCES, "gdelt", boom)
    out = fetch_news(["ACME"], ["yahoo", "google", "gdelt"], days=7, pause=0)
    assert len(out) == 2


def _yf_like(tickers, days=5):
    idx = pd.date_range("2026-12-01", periods=days, freq="B", tz="America/New_York")
    cols = pd.MultiIndex.from_product([tickers, ["Open", "High", "Low", "Close", "Adj Close", "Volume"]])
    data = np.arange(days * len(cols), dtype=float).reshape(days, len(cols)) + 1
    return pd.DataFrame(data, index=idx, columns=cols)


def test_normalize_multiindex_both_layouts():
    raw = _yf_like(["AAPL", "MSFT"])
    a = normalize_download(raw, ["AAPL", "MSFT"])
    b = normalize_download(raw.swaplevel(axis=1), ["AAPL", "MSFT"])
    assert set(a["ticker"]) == {"AAPL", "MSFT"} and len(a) == 10
    pd.testing.assert_frame_equal(a, b)
    assert a["date"].dt.tz is None
    assert list(a.columns) == ["open", "high", "low", "close", "adj_close", "volume", "date", "ticker"]


def test_normalize_single_ticker_flat_columns():
    raw = _yf_like(["AAPL"]).droplevel(0, axis=1)
    out = normalize_download(raw, ["aapl"])
    assert set(out["ticker"]) == {"AAPL"} and len(out) == 5


def test_sample_is_deterministic_and_fictional(sample):
    from finintel.ingest.sample import generate_sample

    again = generate_sample(seed=3)
    pd.testing.assert_frame_equal(sample.prices, again.prices)
    assert all(a.url.startswith("https://example.com/") for a in sample.articles)
    assert set(sample.events["kind"]) == {"event", "market", "news_only"}
