"""The engine: ingest -> sentiment -> features -> anomalies -> insights -> brief."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from .anomaly.detectors import detect
from .anomaly.features import build_features
from .config import Settings
from .insights import build_insights
from .llm import get_llm
from .models import Insight
from .report import render_brief, snapshot
from .storage import Store

log = logging.getLogger(__name__)


class Engine:
    def __init__(self, settings: Settings, store: Store | None = None):
        self.s = settings
        self.store = store or Store(settings.db_path)

    # 1. collect ------------------------------------------------------------------------
    def ingest(self, sample: bool = False, seed: int = 7) -> dict:
        if sample:
            from .ingest.sample import generate_sample

            data = generate_sample(seed=seed)
            n_prices = self.store.upsert_prices(data.prices)
            n_new = self.store.upsert_articles(data.articles)
            return {"prices": n_prices, "articles_new": n_new}

        from .ingest.news import fetch_news
        from .ingest.prices import fetch_prices

        prices = fetch_prices(self.s.all_symbols, self.s.price_period)
        n_prices = self.store.upsert_prices(prices)
        articles = fetch_news(self.s.tickers, self.s.news_sources, self.s.news_days)
        n_new = self.store.upsert_articles(articles)
        log.info("Stored %d price rows and %d new articles (%d fetched)", n_prices, n_new, len(articles))
        return {"prices": n_prices, "articles_fetched": len(articles), "articles_new": n_new}

    # 2. sentiment ------------------------------------------------------------------------
    def score(self, backend: str | None = None) -> dict:
        from .sentiment import get_scorer

        todo = self.store.unscored_articles()
        if not todo:
            return {"scored": 0}
        scorer = get_scorer(backend or self.s.sentiment_backend)
        results = scorer.score([t for _, t in todo])
        self.store.save_sentiment(scorer.name, list(zip([i for i, _ in todo], results)))
        return {"scored": len(todo), "model": scorer.name}

    # 3. anomalies -----------------------------------------------------------------------
    def features(self) -> pd.DataFrame:
        prices = self.store.load_prices()
        if prices.empty:
            raise RuntimeError("No prices stored yet. Run `ingest` (or `demo`) first.")
        bench = self._benchmark(prices)
        return build_features(prices, self.store.load_articles(), benchmark=bench)

    def analyze(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        feats = self.features()
        feats, anomalies = detect(feats, self.s.zscore_threshold, self.s.iforest_contamination)
        self.store.replace_anomalies(anomalies)
        return feats, anomalies

    # 4. insights ------------------------------------------------------------------------
    def insights(self, use_llm: bool = True) -> list[Insight]:
        anomalies = self.store.load_anomalies()
        articles = self.store.load_articles()
        watch = [t for t in self.store.load_prices()["ticker"].unique()
                 if t != self._benchmark(self.store.load_prices())]
        llm = get_llm(self.s.llm_provider) if use_llm else None
        items = build_insights(anomalies, articles, watch, self.s.zscore_threshold, llm=llm)
        self.store.replace_insights(items)
        return items

    def report(self, path: Path | None = None, limit: int = 12) -> Path:
        feats = self.features()
        snap = snapshot(feats, self.store.load_articles(), self.store.load_anomalies())
        text = render_brief(snap, self.store.load_insights(), limit=limit)
        path = path or self.s.report_dir / f"brief_{feats['date'].max():%Y-%m-%d}.md"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return path

    def run(self, sample: bool = False, use_llm: bool = True) -> dict:
        summary = {"ingest": self.ingest(sample=sample), "sentiment": self.score()}
        _, anomalies = self.analyze()
        summary["anomalies"] = len(anomalies)
        summary["insights"] = len(self.insights(use_llm=use_llm))
        summary["report"] = str(self.report())
        return summary

    def _benchmark(self, prices: pd.DataFrame) -> str | None:
        present = set(prices["ticker"])
        for b in (self.s.benchmark, "MKT"):
            if b and b in present:
                return b
        return None
