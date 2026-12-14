import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture(scope="session")
def sample():
    from finintel.ingest.sample import generate_sample

    return generate_sample(seed=3)


@pytest.fixture(scope="session")
def scored_articles(sample):
    from finintel.sentiment.lexicon import LexiconScorer

    scores = LexiconScorer().score([a.text for a in sample.articles])
    return pd.DataFrame({
        "ticker": [a.ticker for a in sample.articles],
        "published": pd.to_datetime([a.published for a in sample.articles], utc=True),
        "title": [a.title for a in sample.articles],
        "source": [a.source for a in sample.articles],
        "url": [a.url for a in sample.articles],
        "score": [s.score for s in scores],
        "label": [s.label for s in scores],
    })
