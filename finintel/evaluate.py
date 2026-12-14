"""Measure the detectors on planted anomalies, and the sentiment model on labelled text.

Detector benchmark: we simulate many markets (different seeds), each with known
event days, and score every method per ticker-day. The day after an event is
left out of the count, since heavy follow-through volume there is real, not a
false alarm.
"""

from __future__ import annotations

import pandas as pd

from .anomaly.detectors import detect
from .anomaly.features import build_features
from .ingest.sample import SAMPLE_BENCHMARK, generate_sample


def _prf(flag: pd.Series, truth: pd.Series) -> dict:
    tp = int((flag & truth).sum())
    fp = int((flag & ~truth).sum())
    fn = int((~flag & truth).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": p, "recall": r, "f1": f1}


def evaluate_detectors(seeds: int = 20, z_threshold: float = 3.5,
                       contamination: float = 0.03) -> dict[str, pd.DataFrame]:
    from .sentiment.lexicon import LexiconScorer

    scorer = LexiconScorer()
    frames = []
    for seed in range(seeds):
        data = generate_sample(seed=seed)
        scores = scorer.score([a.text for a in data.articles])
        arts = pd.DataFrame({
            "ticker": [a.ticker for a in data.articles],
            "published": pd.to_datetime([a.published for a in data.articles], utc=True),
            "score": [s.score for s in scores],
        })
        f, _ = detect(build_features(data.prices, arts, SAMPLE_BENCHMARK), z_threshold, contamination)
        ev = data.events.assign(date=lambda d: pd.to_datetime(d["date"]))
        f = f.merge(ev[["ticker", "date", "kind"]].rename(columns={"kind": "truth"}),
                    on=["ticker", "date"], how="left")
        after = ev[ev["kind"] != "news_only"].assign(date=lambda d: d["date"] + pd.offsets.BDay(1))
        f = f.merge(after[["ticker", "date"]].assign(after_event=True), on=["ticker", "date"], how="left")
        f["after_event"] = f["after_event"].fillna(False).astype(bool)
        # naive baseline: |return| above 3 standard deviations of the whole year (uses the future)
        f["flag_naive"] = f["ret"].abs() > 3 * f.groupby("ticker")["ret"].transform("std")
        f["seed"] = seed
        frames.append(f[f["ret_z"].notna()])
    df = pd.concat(frames, ignore_index=True)

    price = df[~df["after_event"] & (df["truth"] != "news_only")]
    truth = price["truth"].isin(["event", "market"])
    methods = {
        "naive 3-sigma on raw returns": price["flag_naive"],
        "robust z-score": price["flag_zscore"],
        "isolation forest": price["flag_iforest"],
        "z-score OR forest": price["flag_zscore"] | price["flag_iforest"],
        "z-score AND forest": price["flag_zscore"] & price["flag_iforest"],
    }
    rows = []
    for name, flag in methods.items():
        row = {"method": name, **_prf(flag.astype(bool), truth)}
        for kind in ("event", "market"):
            mask = price["truth"] == kind
            row[f"recall_{kind}"] = float(flag[mask].mean()) if mask.any() else float("nan")
        rows.append(row)
    price_table = pd.DataFrame(rows)

    news = df[~df["truth"].isin(["event", "market"]) & ~df["after_event"]]
    news_table = pd.DataFrame([{"method": "news burst / tone shift",
                                **_prf(news["flag_news"].astype(bool), news["truth"] == "news_only")}])
    sweep = []
    for k in (3.0, 3.5, 4.0, 4.5, 5.0):
        z = pd.concat([price["ret_z"].abs(), price["excess_z"].abs(), price["vol_z"]], axis=1).max(axis=1)
        sweep.append({"threshold": k, **_prf(z >= k, truth)})
    meta = pd.DataFrame([{"seeds": seeds, "z_threshold": z_threshold, "contamination": contamination, "ticker_days": len(price), "price_events": int(truth.sum()),
                          "news_only_events": int((news["truth"] == "news_only").sum())}])
    return {"price": price_table, "news": news_table, "zscore_sweep": pd.DataFrame(sweep), "meta": meta}


def evaluate_sentiment(path: str, backend: str = "auto") -> dict:
    """Accuracy on a labelled file: CSV with text,label columns, or the Financial
    PhraseBank format (one `sentence@label` per line)."""
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

    from .sentiment import get_scorer

    if path.endswith(".csv"):
        df = pd.read_csv(path)
    else:
        rows = []
        with open(path, encoding="latin-1") as fh:
            for line in fh:
                if "@" in line:
                    text, label = line.rsplit("@", 1)
                    rows.append({"text": text.strip(), "label": label.strip()})
        df = pd.DataFrame(rows)
    scorer = get_scorer(backend)
    pred = [r.label for r in scorer.score(df["text"].astype(str).tolist())]
    labels = ["negative", "neutral", "positive"]
    return {
        "model": scorer.name, "n": len(df), "accuracy": accuracy_score(df["label"], pred),
        "report": classification_report(df["label"], pred, labels=labels, digits=3, zero_division=0),
        "confusion": pd.DataFrame(confusion_matrix(df["label"], pred, labels=labels),
                                  index=labels, columns=labels),
    }
