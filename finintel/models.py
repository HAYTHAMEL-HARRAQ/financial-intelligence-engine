"""Plain data objects shared across the pipeline."""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone


@dataclass
class Article:
    ticker: str
    title: str
    url: str
    published: datetime  # always timezone-aware UTC
    source: str = ""  # publisher, e.g. "Reuters"
    provider: str = ""  # where we got it: yahoo | google | gdelt | sample
    summary: str = ""

    @property
    def id(self) -> str:
        key = f"{self.ticker}|{self.url or self.title}".encode()
        return hashlib.sha1(key).hexdigest()[:16]

    @property
    def text(self) -> str:
        """What the sentiment model reads: the headline, plus the summary when it adds something."""
        if self.summary and self.summary.strip() and self.summary.strip() != self.title.strip():
            return f"{self.title}. {self.summary}"[:512]
        return self.title


@dataclass
class SentimentResult:
    label: str  # positive | negative | neutral
    score: float  # positive minus negative probability, in [-1, 1]
    positive: float
    negative: float
    neutral: float


@dataclass
class Insight:
    ticker: str
    date: str  # trading day, YYYY-MM-DD
    severity: str  # high | medium | low
    title: str
    summary: str
    tags: list[str] = field(default_factory=list)
    metrics: dict = field(default_factory=dict)
    evidence: list[dict] = field(default_factory=list)

    @property
    def id(self) -> str:
        return hashlib.sha1(f"{self.ticker}|{self.date}".encode()).hexdigest()[:16]

    def to_dict(self) -> dict:
        return asdict(self)


def utc(dt: datetime) -> datetime:
    """Return dt as an aware UTC datetime (naive input is assumed to be UTC)."""
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)
