"""Daily features per ticker, built only from information available before each day.

Every baseline (median, MAD, beta, mean news count) is computed on a trailing
window and shifted by one day, so a day is always judged against its own past
and never against itself or the future.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

WINDOW = 40  # trading days of history for the baselines (about two months)
MIN_PERIODS = 20
MAD_SCALE = 1.4826  # makes the MAD comparable to a standard deviation for normal data

PRICE_FEATURES = ["ret_z", "excess_z", "vol_z", "range_z", "gap_z"]
NEWS_FEATURES = ["news_z", "tone_z"]


def _mad(x: np.ndarray) -> float:
    return float(np.median(np.abs(x - np.median(x))))


def robust_z(s: pd.Series, window: int = WINDOW, min_periods: int = MIN_PERIODS) -> pd.Series:
    """(x - trailing median) / (1.4826 * trailing MAD), using only past values.

    Median and MAD barely move when an earlier outlier enters the window, so one
    big event doesn't blind the detector to the next one, as a plain std would.
    """
    past = s.shift(1).rolling(window, min_periods=min_periods)
    med = past.median()
    mad = past.apply(_mad, raw=True) * MAD_SCALE
    mad = mad.where(mad > 1e-12)
    return (s - med) / mad


def map_to_trading_day(published: pd.Series, trading_days: pd.DatetimeIndex) -> pd.Series:
    """Assign each article to the session it can first affect.

    US markets close at 21:00 UTC (20:00 in summer), so we shift timestamps by
    three hours: an article published after the close counts for the next session.
    Weekend and holiday news rolls forward to the next trading day.
    """
    days = trading_days.sort_values()
    shifted = (pd.to_datetime(published, utc=True) + pd.Timedelta(hours=3)).dt.tz_localize(None).dt.normalize()
    pos = days.searchsorted(shifted.to_numpy(), side="left")
    out = pd.Series(pd.NaT, index=published.index, dtype="datetime64[ns]")
    ok = pos < len(days)
    out[ok] = days[pos[ok]]
    return out


def news_daily(articles: pd.DataFrame, ticker: str, trading_days: pd.DatetimeIndex) -> pd.DataFrame:
    cols = ["n_articles", "tone_sum", "sent_mean"]
    if articles is None or articles.empty:
        return pd.DataFrame(0.0, index=trading_days, columns=cols).assign(sent_mean=np.nan)
    a = articles[articles["ticker"] == ticker].copy()
    if a.empty:
        return pd.DataFrame(0.0, index=trading_days, columns=cols).assign(sent_mean=np.nan)
    a["day"] = map_to_trading_day(a["published"], trading_days)
    a = a.dropna(subset=["day"])
    a["score"] = a["score"].astype(float).fillna(0.0)
    g = a.groupby("day")["score"]
    daily = pd.DataFrame({"n_articles": g.size(), "tone_sum": g.sum(), "sent_mean": g.mean()})
    daily = daily.reindex(trading_days)
    daily[["n_articles", "tone_sum"]] = daily[["n_articles", "tone_sum"]].fillna(0.0)
    return daily


def build_features(prices: pd.DataFrame, articles: pd.DataFrame | None = None,
                   benchmark: str | None = None) -> pd.DataFrame:
    """prices: long table (ticker, date, open, high, low, close, volume).
    articles: ticker, published (UTC), score. Returns one row per ticker-day."""
    prices = prices.sort_values(["ticker", "date"])
    bench_ret = None
    if benchmark and benchmark in set(prices["ticker"]):
        b = prices[prices["ticker"] == benchmark].set_index("date")["close"]
        bench_ret = np.log(b / b.shift(1))

    frames = []
    tickers = [t for t in prices["ticker"].unique() if t != benchmark] or list(prices["ticker"].unique())
    if bench_ret is None:
        # No benchmark: use the equal-weight average of the watchlist as "the market".
        wide = prices.pivot(index="date", columns="ticker", values="close")
        bench_ret = np.log(wide / wide.shift(1)).mean(axis=1)

    for t in tickers:
        p = prices[prices["ticker"] == t].set_index("date")
        f = pd.DataFrame(index=p.index)
        f["close"] = p["close"]
        f["volume"] = p["volume"]
        f["ret"] = np.log(p["close"] / p["close"].shift(1))
        f["gap"] = np.log(p["open"] / p["close"].shift(1))
        f["range"] = (p["high"] - p["low"]) / p["close"]
        mkt = bench_ret.reindex(f.index)
        f["market_ret"] = mkt
        cov = f["ret"].rolling(60, min_periods=MIN_PERIODS).cov(mkt).shift(1)
        var = mkt.rolling(60, min_periods=MIN_PERIODS).var().shift(1)
        f["beta"] = (cov / var).clip(-1, 3).fillna(1.0)
        f["excess_ret"] = f["ret"] - f["beta"] * mkt.fillna(0.0)

        f["ret_z"] = robust_z(f["ret"])
        f["excess_z"] = robust_z(f["excess_ret"])
        f["vol_z"] = robust_z(np.log(p["volume"].clip(lower=1)))
        usual_vol = p["volume"].shift(1).rolling(WINDOW, min_periods=MIN_PERIODS).median()
        f["vol_ratio"] = p["volume"] / usual_vol
        f["range_z"] = robust_z(f["range"])
        f["gap_z"] = robust_z(f["gap"])
        f["market_z"] = robust_z(mkt)

        news = news_daily(articles, t, f.index)
        f = f.join(news)
        # News counts are small integers, so a Poisson-style scale (never below
        # sqrt(0.5)) is steadier than a rolling std that is often zero.
        hist_n = f["n_articles"].shift(1).rolling(WINDOW, min_periods=MIN_PERIODS)
        scale_n = np.sqrt(np.maximum(np.maximum(hist_n.mean(), hist_n.var()), 0.5))
        f["news_z"] = (f["n_articles"] - hist_n.mean()) / scale_n
        hist_t = f["tone_sum"].shift(1).rolling(WINDOW, min_periods=MIN_PERIODS)
        f["tone_z"] = (f["tone_sum"] - hist_t.mean()) / (hist_t.std() + 0.25)

        f["ticker"] = t
        frames.append(f.reset_index().rename(columns={"index": "date"}))
    out = pd.concat(frames, ignore_index=True)
    return out
