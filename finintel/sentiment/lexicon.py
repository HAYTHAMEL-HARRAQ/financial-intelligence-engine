"""VADER, tuned for financial headlines.

Plain VADER was built for social media, so it sees "beats estimates" or
"shares plunge" as neutral. We add finance terms (inspired by the
Loughran-McDonald word lists) with VADER-scale weights from -4 to +4, and
neutralise a few words that VADER scores but that carry no tone in finance
("share", "gross", "interest"...).
"""

from __future__ import annotations

from ..models import SentimentResult
from . import label_for

FINANCE_TERMS = {
    # positive
    "beat": 2.0, "beats": 2.0, "topped": 1.8, "tops": 1.5, "surge": 2.6, "surges": 2.6, "surged": 2.6,
    "soar": 2.8, "soars": 2.8, "soared": 2.8, "jump": 2.0, "jumps": 2.0, "jumped": 2.0,
    "rally": 2.0, "rallies": 2.0, "rallied": 2.0, "climb": 1.4, "climbs": 1.4, "gain": 1.4,
    "gains": 1.4, "rebound": 1.5, "rebounds": 1.5, "upgrade": 2.2, "upgrades": 2.2,
    "upgraded": 2.2, "outperform": 2.0, "outperforms": 2.0, "overweight": 1.4, "bullish": 2.4,
    "record": 1.2, "raises": 1.2, "raised": 1.2, "boost": 1.6, "boosts": 1.6, "profit": 1.2,
    "profitable": 1.8, "growth": 1.2, "expands": 1.0, "wins": 2.0, "dividend": 0.8,
    "buyback": 1.2, "upbeat": 2.0, "strong": 1.6, "robust": 1.6, "higher": 0.8,
    # negative
    "miss": -2.0, "misses": -2.0, "missed": -2.0, "plunge": -3.0, "plunges": -3.0, "plunged": -3.0,
    "tumble": -2.6, "tumbles": -2.6, "tumbled": -2.6, "slump": -2.6, "slumps": -2.6,
    "sink": -2.2, "sinks": -2.2, "slide": -1.8, "slides": -1.8, "fall": -1.6, "falls": -1.6,
    "fell": -1.6, "drop": -1.8, "drops": -1.8, "dropped": -1.8, "decline": -1.6, "declines": -1.6,
    "slip": -1.0, "slips": -1.0, "selloff": -2.6, "sell-off": -2.6, "downgrade": -2.2,
    "downgrades": -2.2, "downgraded": -2.2, "underperform": -2.0, "underweight": -1.4,
    "bearish": -2.4, "cut": -1.2, "cuts": -1.4, "slashes": -2.2, "layoffs": -2.2,
    "lawsuit": -1.8, "probe": -2.0, "investigation": -1.8, "fraud": -3.2, "recall": -2.2,
    "recalls": -2.2, "bankruptcy": -3.6, "default": -2.6, "losses": -2.0, "loss": -1.8,
    "weak": -1.8, "weaker": -1.8, "warns": -2.0, "warning": -1.8, "resigns": -1.6,
    "short-seller": -1.4, "rattles": -1.8, "volatility": -0.8, "inflation": -0.6,
    "concerns": -1.4, "lower": -0.8, "headwinds": -1.6, "shortfall": -2.0,
}
NEUTRAL_IN_FINANCE = ["share", "shares", "gross", "interest", "capital", "liability", "tax",
                      "risk", "fund", "funds", "united", "trust", "credit", "security"]


class LexiconScorer:
    name = "vader-finance"

    def __init__(self):
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

        self.analyzer = SentimentIntensityAnalyzer()
        for w in NEUTRAL_IN_FINANCE:
            self.analyzer.lexicon.pop(w, None)
        self.analyzer.lexicon.update(FINANCE_TERMS)

    def score(self, texts: list[str]) -> list[SentimentResult]:
        out = []
        for text in texts:
            s = self.analyzer.polarity_scores(text or "")
            compound = float(s["compound"])
            out.append(SentimentResult(label=label_for(compound), score=compound,
                                       positive=s["pos"], negative=s["neg"], neutral=s["neu"]))
        return out
