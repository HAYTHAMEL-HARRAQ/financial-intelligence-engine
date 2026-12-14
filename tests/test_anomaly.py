import numpy as np
import pandas as pd

from finintel.anomaly.detectors import detect
from finintel.anomaly.features import build_features, map_to_trading_day, robust_z


def test_robust_z_uses_only_the_past():
    s = pd.Series(np.r_[np.random.default_rng(0).normal(0, 1, 60), 50.0])
    z = robust_z(s, window=40, min_periods=20)
    assert z.iloc[-1] > 20  # the spike is judged against history, not itself
    # changing a future value must not change earlier z-scores
    s2 = s.copy()
    s2.iloc[-1] = -50
    pd.testing.assert_series_equal(z.iloc[:-1], robust_z(s2, 40, 20).iloc[:-1])


def test_robust_z_not_blinded_by_previous_outlier():
    rng = np.random.default_rng(1)
    s = pd.Series(rng.normal(0, 1, 80))
    s.iloc[50] = 40
    s.iloc[60] = 8
    assert robust_z(s).iloc[60] > 5


def test_after_close_news_counts_for_next_session():
    days = pd.DatetimeIndex(pd.to_datetime(["2026-12-10", "2026-12-11", "2026-12-14"]))
    pub = pd.Series(pd.to_datetime([
        "2026-12-10T14:00Z",  # during the session -> same day
        "2026-12-10T22:30Z",  # after the close -> next day
        "2026-12-12T10:00Z",  # Saturday -> Monday
        "2026-12-15T10:00Z",  # after the last day we have -> dropped
    ], utc=True))
    out = map_to_trading_day(pub, days)
    assert list(out.iloc[:3].dt.strftime("%Y-%m-%d")) == ["2026-12-10", "2026-12-11", "2026-12-14"]
    assert pd.isna(out.iloc[3])


def test_detectors_find_planted_events(sample, scored_articles):
    feats = build_features(sample.prices, scored_articles, benchmark="MKT")
    assert "MKT" not in set(feats["ticker"])
    _, anomalies = detect(feats)
    events = sample.events[sample.events["kind"] == "event"].assign(date=lambda d: pd.to_datetime(d["date"]))
    hits = events.merge(anomalies, on=["ticker", "date"])
    assert len(hits) / len(events) >= 0.9
    both = anomalies[anomalies["detectors"].map(lambda d: "zscore" in d and "iforest" in d)]
    truth = set(zip(sample.events["ticker"], pd.to_datetime(sample.events["date"])))
    precision = np.mean([(t, d) in truth for t, d in zip(both["ticker"], both["date"])])
    assert precision >= 0.6


def test_features_without_benchmark_or_news(sample):
    prices = sample.prices[sample.prices["ticker"] != "MKT"]
    feats = build_features(prices, None, benchmark=None)
    assert {"ret_z", "excess_z", "vol_z", "news_z"} <= set(feats.columns)
    assert (feats["n_articles"] == 0).all()
