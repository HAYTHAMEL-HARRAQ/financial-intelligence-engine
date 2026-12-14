"""Three detectors and the rule that combines them.

* StatisticalDetector - robust z-score thresholds on return, market-adjusted
  return and volume. Transparent: every flag comes with the number that crossed.
* IsolationForestDetector - an unsupervised model over all price features at
  once, fitted per ticker. Catches unusual combinations (say, a large gap on
  heavy volume) where no single number crosses its threshold.
* NewsDetector - bursts in news volume or a sharp swing in news tone, even when
  the price did not move (yet).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from .features import MIN_PERIODS, PRICE_FEATURES


@dataclass
class StatisticalDetector:
    threshold: float = 3.5
    name: str = "zscore"

    def score(self, f: pd.DataFrame) -> pd.Series:
        """Largest standardized deviation of the day, relative to the threshold (>=1 means flagged)."""
        parts = pd.concat([f["ret_z"].abs(), f["excess_z"].abs(), f["vol_z"]], axis=1)
        return parts.max(axis=1, skipna=True).fillna(0.0) / self.threshold

    def flag(self, f: pd.DataFrame) -> pd.Series:
        return self.score(f) >= 1.0


@dataclass
class IsolationForestDetector:
    contamination: float = 0.03
    n_estimators: int = 300
    random_state: int = 0
    name: str = "iforest"

    def _fit_predict(self, f: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
        X = f[PRICE_FEATURES].clip(-15, 15)
        ready = X.notna().all(axis=1)
        scores = pd.Series(0.0, index=f.index)
        flags = pd.Series(False, index=f.index)
        if ready.sum() < MIN_PERIODS:
            return scores, flags
        model = IsolationForest(n_estimators=self.n_estimators, contamination=self.contamination,
                                random_state=self.random_state)
        Xr = X[ready].to_numpy()
        model.fit(Xr)
        raw = -model.score_samples(Xr)  # higher = more isolated
        scores[ready] = raw / -model.offset_  # >1 means beyond the contamination cut-off
        flags[ready] = model.predict(Xr) == -1
        return scores, flags

    def run(self, features: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
        scores = pd.Series(0.0, index=features.index)
        flags = pd.Series(False, index=features.index)
        for _, f in features.groupby("ticker"):
            s, fl = self._fit_predict(f)
            scores[f.index] = s
            flags[f.index] = fl
        return scores, flags


@dataclass
class NewsDetector:
    threshold: float = 3.0
    min_articles: int = 3
    name: str = "news"

    def flag(self, f: pd.DataFrame) -> pd.Series:
        burst = (f["news_z"] >= self.threshold) & (f["n_articles"] >= self.min_articles)
        tone = (f["tone_z"].abs() >= self.threshold) & (f["n_articles"] >= 2)
        return (burst | tone).fillna(False)


def detect(features: pd.DataFrame, z_threshold: float = 3.5,
           contamination: float = 0.03) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run all detectors. Returns (features with detector columns, anomalies table)."""
    f = features.copy().reset_index(drop=True)
    stat = StatisticalDetector(z_threshold)
    f["z_score"] = stat.score(f)
    f["flag_zscore"] = f["z_score"] >= 1.0
    f["if_score"], f["flag_iforest"] = IsolationForestDetector(contamination).run(f)
    f["flag_news"] = NewsDetector().flag(f)

    any_flag = f[["flag_zscore", "flag_iforest", "flag_news"]].any(axis=1)
    rows = []
    for r in f[any_flag].itertuples(index=False):
        detectors = [n for n in ("zscore", "iforest", "news") if getattr(r, f"flag_{n}")]
        price_like = r.flag_zscore or r.flag_iforest
        big_ret = max(_abs(r.ret_z), _abs(r.excess_z)) >= z_threshold
        if price_like and r.flag_news:
            kind = "price+news"
        elif price_like:
            kind = "price" if big_ret or not (r.vol_z >= z_threshold) else "volume"
        else:
            kind = "news"
        strength = max(r.z_score, r.if_score if r.flag_iforest else 0.0)
        n_price = int(r.flag_zscore) + int(r.flag_iforest)
        if n_price == 2 and strength >= 1.5:
            severity = "high"
        elif n_price == 2 or strength >= 1.4 or kind == "price+news":
            severity = "medium"
        else:
            severity = "low"
        metrics = {k: _round(getattr(r, k)) for k in
                   ("ret", "excess_ret", "ret_z", "excess_z", "vol_z", "vol_ratio", "gap_z", "market_z",
                    "n_articles", "sent_mean", "news_z", "tone_z", "beta")}
        rows.append({"ticker": r.ticker, "date": r.date, "kind": kind, "score": float(strength),
                     "severity": severity, "detectors": detectors, "metrics": metrics})
    anomalies = pd.DataFrame(rows, columns=["ticker", "date", "kind", "score", "severity",
                                            "detectors", "metrics"])
    return f, anomalies


def _abs(x) -> float:
    return 0.0 if x is None or (isinstance(x, float) and np.isnan(x)) else abs(float(x))


def _round(x):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return None
    return round(float(x), 4)
