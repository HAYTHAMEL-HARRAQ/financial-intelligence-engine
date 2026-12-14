"""Daily OHLCV prices from Yahoo Finance through yfinance (free, no key)."""

from __future__ import annotations

import logging

import pandas as pd

log = logging.getLogger(__name__)

FIELDS = {"Open": "open", "High": "high", "Low": "low", "Close": "close",
          "Adj Close": "adj_close", "Volume": "volume"}


def normalize_download(raw: pd.DataFrame, tickers: list[str]) -> pd.DataFrame:
    """Turn yfinance.download output (wide, often MultiIndex) into one long table.

    Output columns: ticker, date, open, high, low, close, adj_close, volume.
    """
    if raw is None or raw.empty:
        return pd.DataFrame(columns=["ticker", "date", *FIELDS.values()])
    frames = []
    if isinstance(raw.columns, pd.MultiIndex):
        # The field level is whichever level contains "Close".
        field_level = 0 if "Close" in raw.columns.get_level_values(0) else 1
        ticker_level = 1 - field_level
        for t in raw.columns.get_level_values(ticker_level).unique():
            sub = raw.xs(t, axis=1, level=ticker_level)
            frames.append(_one(sub, str(t)))
    else:
        frames.append(_one(raw, tickers[0]))
    out = pd.concat(frames, ignore_index=True)
    return out.dropna(subset=["close"]).sort_values(["ticker", "date"]).reset_index(drop=True)


def _one(sub: pd.DataFrame, ticker: str) -> pd.DataFrame:
    df = sub.rename(columns=FIELDS)
    if "adj_close" not in df:
        df["adj_close"] = df["close"]
    df = df[list(FIELDS.values())].copy()
    idx = pd.to_datetime(df.index)
    df["date"] = idx.tz_localize(None) if idx.tz is not None else idx
    df["ticker"] = ticker.upper()
    return df.reset_index(drop=True)


def fetch_prices(tickers: list[str], period: str = "1y") -> pd.DataFrame:
    import yfinance as yf  # imported lazily so tests and the offline demo don't need it

    log.info("Downloading %s of daily prices for %s", period, ", ".join(tickers))
    raw = yf.download(
        tickers, period=period, interval="1d", group_by="ticker",
        auto_adjust=False, progress=False, threads=True,
    )
    df = normalize_download(raw, tickers)
    missing = sorted(set(t.upper() for t in tickers) - set(df["ticker"]))
    if missing:
        log.warning("No price data returned for: %s", ", ".join(missing))
    return df
