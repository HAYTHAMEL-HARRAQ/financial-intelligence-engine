"""Financial sentiment scoring.

Two backends behind one interface:

* ``finbert`` - ProsusAI/finbert, a BERT model fine-tuned on financial text.
  Needs ``torch`` and ``transformers`` (see requirements-finbert.txt) and
  downloads about 440 MB of weights from Hugging Face on first use.
* ``lexicon`` - VADER with a finance vocabulary layered on top. Pure Python,
  instant, no download. Used automatically when FinBERT is not available.
"""

from __future__ import annotations

import logging
from typing import Protocol

from ..models import SentimentResult

log = logging.getLogger(__name__)


class Scorer(Protocol):
    name: str

    def score(self, texts: list[str]) -> list[SentimentResult]: ...


def label_for(score: float, threshold: float = 0.15) -> str:
    if score >= threshold:
        return "positive"
    if score <= -threshold:
        return "negative"
    return "neutral"


def get_scorer(backend: str = "auto") -> Scorer:
    backend = backend.lower()
    if backend in ("auto", "finbert"):
        try:
            from .finbert import FinBertScorer

            return FinBertScorer()
        except Exception as exc:  # ImportError, or the model could not be downloaded
            if backend == "finbert":
                raise
            log.info("FinBERT unavailable (%s); using the finance lexicon scorer", exc)
    from .lexicon import LexiconScorer

    return LexiconScorer()
