"""FinBERT (ProsusAI/finbert) through Hugging Face transformers, CPU friendly."""

from __future__ import annotations

import os

from ..models import SentimentResult
from . import label_for

MODEL_ID = os.environ.get("FIE_FINBERT_MODEL", "ProsusAI/finbert")


class FinBertScorer:
    name = "finbert"

    def __init__(self, batch_size: int = 32):
        from transformers import pipeline  # noqa: requires torch + transformers

        self.batch_size = batch_size
        self.pipe = pipeline("text-classification", model=MODEL_ID, top_k=None, truncation=True)

    def score(self, texts: list[str]) -> list[SentimentResult]:
        if not texts:
            return []
        raw = self.pipe(list(texts), batch_size=self.batch_size)
        out = []
        for scores in raw:
            p = {d["label"].lower(): float(d["score"]) for d in scores}
            pos, neg, neu = p.get("positive", 0.0), p.get("negative", 0.0), p.get("neutral", 0.0)
            s = pos - neg
            out.append(SentimentResult(label=label_for(s, 0.2), score=s,
                                       positive=pos, negative=neg, neutral=neu))
        return out
