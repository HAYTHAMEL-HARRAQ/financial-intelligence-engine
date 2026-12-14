"""Settings, read from environment variables (and an optional .env file)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

try:  # optional: python-dotenv
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover
    pass

DEFAULT_TICKERS = ["AAPL", "MSFT", "NVDA", "TSLA"]

# Names used to search news. Anything missing falls back to the ticker itself.
COMPANY_NAMES = {
    "AAPL": "Apple", "MSFT": "Microsoft", "NVDA": "Nvidia", "TSLA": "Tesla",
    "AMZN": "Amazon", "GOOGL": "Alphabet", "GOOG": "Alphabet", "META": "Meta Platforms",
    "NFLX": "Netflix", "AMD": "AMD", "INTC": "Intel", "JPM": "JPMorgan",
    "BAC": "Bank of America", "XOM": "Exxon Mobil", "ORCL": "Oracle", "CRM": "Salesforce",
    "ASML": "ASML", "SAP": "SAP", "MC.PA": "LVMH", "AIR.PA": "Airbus", "TTE": "TotalEnergies",
    "SPY": "S&P 500", "QQQ": "Nasdaq 100",
}


def _list(value: str | None, default: list[str]) -> list[str]:
    if not value:
        return list(default)
    return [v.strip().upper() for v in value.split(",") if v.strip()]


@dataclass
class Settings:
    db_path: Path = Path("data/finintel.db")
    tickers: list[str] = field(default_factory=lambda: list(DEFAULT_TICKERS))
    benchmark: str | None = "SPY"
    price_period: str = "1y"
    news_days: int = 30
    news_sources: list[str] = field(default_factory=lambda: ["yahoo", "google", "gdelt"])
    sentiment_backend: str = "auto"  # auto | finbert | lexicon
    zscore_threshold: float = 3.5
    iforest_contamination: float = 0.03
    llm_provider: str = "none"
    report_dir: Path = Path("reports")

    @classmethod
    def from_env(cls) -> "Settings":
        env = os.environ.get
        bench = env("FIE_BENCHMARK", "SPY").strip().upper()
        return cls(
            db_path=Path(env("FIE_DB", "data/finintel.db")),
            tickers=_list(env("FIE_TICKERS"), DEFAULT_TICKERS),
            benchmark=bench or None,
            price_period=env("FIE_PRICE_PERIOD", "1y"),
            news_days=int(env("FIE_NEWS_DAYS", "30")),
            news_sources=[s.lower() for s in _list(env("FIE_NEWS_SOURCES"), ["yahoo", "google", "gdelt"])],
            sentiment_backend=env("FIE_SENTIMENT", "auto").lower(),
            zscore_threshold=float(env("FIE_Z_THRESHOLD", "3.5")),
            iforest_contamination=float(env("FIE_IFOREST_CONTAMINATION", "0.03")),
            llm_provider=env("LLM_PROVIDER", "none").lower(),
            report_dir=Path(env("FIE_REPORT_DIR", "reports")),
        )

    @property
    def all_symbols(self) -> list[str]:
        """Watchlist plus the benchmark (used for market-wide context)."""
        syms = list(self.tickers)
        if self.benchmark and self.benchmark not in syms:
            syms.append(self.benchmark)
        return syms


def company_name(ticker: str) -> str:
    return COMPANY_NAMES.get(ticker.upper(), ticker.upper())
