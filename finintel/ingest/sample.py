"""Offline sample market: fictional companies, simulated prices, template headlines.

Used for the demo, the tests and the detector benchmark. Nothing here is real
market data. The companies are invented so no headline can be mistaken for news
about a real firm. Because the anomalies are planted, we know the ground truth
and can measure precision and recall of the detectors.

The simulation is deliberately not trivial: returns follow a GARCH(1,1) process
with Student-t shocks (fat tails and volatility clusters), volume rises with
absolute returns, and stocks share a market factor. So ordinary days also
produce big-looking moves, and a detector has to separate those from events.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from ..models import Article

SAMPLE_COMPANIES = {
    "NOVA": ("Nova Robotics", 1.2, 0.020),
    "HELX": ("Helix Biotherapeutics", 0.8, 0.026),
    "QGRD": ("Quantum Grid Energy", 1.0, 0.017),
    "ORBT": ("Orbit Logistics", 0.9, 0.014),
}
SAMPLE_BENCHMARK = "MKT"
SAMPLE_END = "2026-12-11"

POSITIVE = [
    "{name} beats quarterly estimates and raises full-year guidance",
    "{name} shares surge after record quarterly revenue",
    "Analysts upgrade {name} to outperform after strong results",
    "{name} wins major multi-year contract, stock jumps",
    "{name} soars as new product demand tops expectations",
]
NEGATIVE = [
    "{name} misses earnings estimates and cuts outlook",
    "{name} shares plunge after regulators open probe",
    "{name} recalls flagship product, shares tumble",
    "Analyst downgrades {name}, citing weak demand",
    "{name} slumps as chief executive resigns unexpectedly",
]
BACKGROUND = [
    "{name} to present at industry conference next month",
    "{name} declares regular quarterly dividend",
    "What to watch in {name}'s sector this week",
    "{name} names new chief financial officer",
    "{name} expands partnership in Europe",
    "Investors weigh {name} valuation ahead of earnings",
    "{name} opens new office as it hires engineers",
    "{name} shares edge higher in quiet trading",
    "{name} shares slip slightly with the broader market",
]
RUMOR = [
    "Short seller targets {name} in critical new report",
    "{name} rejects short-seller claims of weak accounting",
    "Concerns grow over {name} supply chain, sources say",
    "{name} faces questions from investors over disclosure",
    "Lawsuit filed against {name} over product claims",
]
MARKET_DOWN = [
    "Stocks slide as hot inflation data rattles investors",
    "Global selloff hits equities after surprise rate hike",
]


@dataclass
class SampleData:
    prices: pd.DataFrame
    articles: list[Article]
    events: pd.DataFrame  # ground truth: ticker, date, kind, direction


def _garch(n: int, rng: np.random.Generator, vol: float, nu: float = 5.0) -> np.ndarray:
    """GARCH(1,1) with Student-t shocks scaled to unit variance."""
    omega, alpha, beta = vol**2 * 0.06, 0.09, 0.85  # long-run variance = vol**2
    shocks = rng.standard_t(nu, n) / np.sqrt(nu / (nu - 2))
    r = np.empty(n)
    var = vol**2
    for t in range(n):
        r[t] = np.sqrt(var) * shocks[t]
        var = omega + alpha * r[t] ** 2 + beta * var
    return r


def _pick_days(rng, n_days: int, k: int, taken: set[int], start: int = 45, gap: int = 8) -> list[int]:
    days: list[int] = []
    tries = 0
    while len(days) < k and tries < 5000:
        tries += 1
        d = int(rng.integers(start, n_days - 2))
        if all(abs(d - x) >= gap for x in list(taken) + days):
            days.append(d)
    return sorted(days)


def generate_sample(n_days: int = 252, seed: int = 7, end: str = SAMPLE_END,
                    events_per_ticker: int = 5, market_events: int = 2,
                    rumors_per_ticker: int = 2) -> SampleData:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(end=end, periods=n_days)
    market = _garch(n_days, rng, vol=0.009)
    market_days = _pick_days(rng, n_days, market_events, set())
    for d in market_days:
        market[d] = -rng.uniform(0.04, 0.06)

    price_rows, articles, events = [], [], []
    for ticker, (name, beta, idio_vol) in SAMPLE_COMPANIES.items():
        idio = _garch(n_days, rng, vol=idio_vol)
        gaps = np.zeros(n_days)
        vol_mult = np.ones(n_days)
        event_days = _pick_days(rng, n_days, events_per_ticker, set(market_days))
        for d in event_days:
            direction = rng.choice([-1, 1])
            idio[d] = direction * rng.uniform(5.0, 9.0) * idio_vol
            gaps[d] = 0.7  # most of an event move happens at the open
            vol_mult[d] = rng.uniform(3.0, 6.0)
            vol_mult[d + 1] = rng.uniform(1.5, 2.5)
            events.append({"ticker": ticker, "date": dates[d], "kind": "event",
                           "direction": int(direction)})
            templates = POSITIVE if direction > 0 else NEGATIVE
            for j in range(int(rng.integers(2, 5))):
                # first story lands the evening before (after the close), the rest on the day
                when = dates[d] - timedelta(hours=2) if j == 0 else dates[d] + timedelta(hours=13 + j)
                articles.append(_article(ticker, name, rng.choice(templates), when, rng))
        for d in market_days:
            vol_mult[d] = rng.uniform(2.0, 3.0)
            events.append({"ticker": ticker, "date": dates[d], "kind": "market", "direction": -1})
            articles.append(_article(ticker, name, rng.choice(MARKET_DOWN), dates[d] + timedelta(hours=15), rng))
        rumor_days = _pick_days(rng, n_days, rumors_per_ticker, set(event_days) | set(market_days))
        for d in rumor_days:
            events.append({"ticker": ticker, "date": dates[d], "kind": "news_only", "direction": -1})
            for j, tpl in enumerate(rng.choice(RUMOR, size=4, replace=False)):
                articles.append(_article(ticker, name, tpl, dates[d] + timedelta(hours=12 + j), rng))
        # background flow of ordinary stories
        for d in range(n_days):
            for _ in range(rng.poisson(0.7)):
                articles.append(_article(ticker, name, rng.choice(BACKGROUND),
                                         dates[d] + timedelta(hours=float(rng.uniform(11, 19))), rng))

        ret = beta * market + idio
        close = 50 * (1 + rng.random()) * np.exp(np.cumsum(ret))
        prev = np.concatenate([[close[0] / np.exp(ret[0])], close[:-1]])
        gap_ret = np.where(gaps > 0, ret * gaps, ret * rng.uniform(-0.3, 0.5, n_days))
        open_ = prev * np.exp(gap_ret)
        wiggle = np.abs(rng.normal(0, idio_vol * 0.6, (2, n_days)))
        high = np.maximum(open_, close) * np.exp(wiggle[0])
        low = np.minimum(open_, close) * np.exp(-wiggle[1])
        base = rng.uniform(2e6, 2e7)
        z = np.abs(ret) / np.std(ret)
        ar = np.zeros(n_days)
        noise = rng.normal(0, 0.18, n_days)
        for t in range(1, n_days):
            ar[t] = 0.6 * ar[t - 1] + noise[t]
        volume = base * np.exp(ar + 0.12 * z) * vol_mult
        price_rows.append(pd.DataFrame({
            "ticker": ticker, "date": dates, "open": open_, "high": high, "low": low,
            "close": close, "adj_close": close, "volume": volume.round(),
        }))

    m_close = 400 * np.exp(np.cumsum(market))
    m_prev = np.concatenate([[m_close[0]], m_close[:-1]])
    price_rows.append(pd.DataFrame({
        "ticker": SAMPLE_BENCHMARK, "date": dates, "open": m_prev, "high": np.maximum(m_prev, m_close) * 1.002,
        "low": np.minimum(m_prev, m_close) * 0.998, "close": m_close, "adj_close": m_close,
        "volume": np.full(n_days, 1e9),
    }))
    prices = pd.concat(price_rows, ignore_index=True)
    return SampleData(prices=prices, articles=articles, events=pd.DataFrame(events))


def _article(ticker: str, name: str, template: str, when: pd.Timestamp | datetime,
             rng: np.random.Generator) -> Article:
    ts = pd.Timestamp(when).to_pydatetime().replace(tzinfo=timezone.utc)
    slug = int(rng.integers(1e6, 9e6))
    return Article(
        ticker=ticker, title=template.format(name=name),
        url=f"https://example.com/sample-news/{ticker.lower()}/{ts:%Y%m%d}/{slug}",
        published=ts, source="Sample Wire (fictional)", provider="sample",
    )
