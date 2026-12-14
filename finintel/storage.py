"""Local SQLite store. One file, no server, easy to inspect with any SQLite client."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from .models import Article, Insight, SentimentResult

SCHEMA = """
CREATE TABLE IF NOT EXISTS prices (
    ticker TEXT NOT NULL, date TEXT NOT NULL,
    open REAL, high REAL, low REAL, close REAL, adj_close REAL, volume REAL,
    PRIMARY KEY (ticker, date)
);
CREATE TABLE IF NOT EXISTS articles (
    id TEXT PRIMARY KEY, ticker TEXT NOT NULL, published TEXT NOT NULL,
    title TEXT NOT NULL, summary TEXT, url TEXT, source TEXT, provider TEXT, fetched_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_articles_ticker_pub ON articles (ticker, published);
CREATE TABLE IF NOT EXISTS sentiment (
    article_id TEXT PRIMARY KEY REFERENCES articles(id), model TEXT, label TEXT,
    score REAL, positive REAL, negative REAL, neutral REAL, scored_at TEXT
);
CREATE TABLE IF NOT EXISTS anomalies (
    ticker TEXT NOT NULL, date TEXT NOT NULL, kind TEXT, score REAL, severity TEXT,
    detectors TEXT, metrics TEXT, created_at TEXT,
    PRIMARY KEY (ticker, date)
);
CREATE TABLE IF NOT EXISTS insights (
    id TEXT PRIMARY KEY, ticker TEXT, date TEXT, severity TEXT, title TEXT, summary TEXT,
    tags TEXT, metrics TEXT, evidence TEXT, created_at TEXT
);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Store:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        if str(path) != ":memory:":
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(path))
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA)

    def close(self) -> None:
        self.conn.close()

    # ---- prices -----------------------------------------------------------------
    def upsert_prices(self, df: pd.DataFrame) -> int:
        """df columns: ticker, date, open, high, low, close, adj_close, volume."""
        if df.empty:
            return 0
        cols = ["ticker", "date", "open", "high", "low", "close", "adj_close", "volume"]
        rows = df[cols].copy()
        rows["date"] = pd.to_datetime(rows["date"]).dt.strftime("%Y-%m-%d")
        records = [tuple(None if pd.isna(v) else v for v in r) for r in rows.itertuples(index=False)]
        self.conn.executemany(
            "INSERT OR REPLACE INTO prices VALUES (?,?,?,?,?,?,?,?)", records
        )
        self.conn.commit()
        return len(records)

    def load_prices(self, tickers: list[str] | None = None) -> pd.DataFrame:
        q = "SELECT * FROM prices"
        params: list = []
        if tickers:
            q += f" WHERE ticker IN ({','.join('?' * len(tickers))})"
            params = list(tickers)
        df = pd.read_sql_query(q + " ORDER BY ticker, date", self.conn, params=params)
        if not df.empty:
            df["date"] = pd.to_datetime(df["date"])
        return df

    # ---- articles + sentiment -----------------------------------------------------
    def upsert_articles(self, articles: list[Article]) -> int:
        """Insert new articles; returns how many were new."""
        before = self.conn.total_changes
        self.conn.executemany(
            "INSERT OR IGNORE INTO articles VALUES (?,?,?,?,?,?,?,?,?)",
            [
                (a.id, a.ticker, a.published.isoformat(), a.title, a.summary, a.url,
                 a.source, a.provider, _now())
                for a in articles
            ],
        )
        self.conn.commit()
        return self.conn.total_changes - before

    def unscored_articles(self) -> list[tuple[str, str]]:
        """(article_id, text) pairs that have no sentiment yet."""
        rows = self.conn.execute(
            "SELECT a.id, a.title, a.summary FROM articles a "
            "LEFT JOIN sentiment s ON s.article_id = a.id WHERE s.article_id IS NULL"
        ).fetchall()
        out = []
        for r in rows:
            summary = (r["summary"] or "").strip()
            text = r["title"] if not summary or summary == r["title"] else f"{r['title']}. {summary}"
            out.append((r["id"], text[:512]))
        return out

    def save_sentiment(self, model: str, results: list[tuple[str, SentimentResult]]) -> None:
        self.conn.executemany(
            "INSERT OR REPLACE INTO sentiment VALUES (?,?,?,?,?,?,?,?)",
            [(aid, model, r.label, r.score, r.positive, r.negative, r.neutral, _now())
             for aid, r in results],
        )
        self.conn.commit()

    def load_articles(self, tickers: list[str] | None = None) -> pd.DataFrame:
        q = (
            "SELECT a.id, a.ticker, a.published, a.title, a.summary, a.url, a.source, a.provider, "
            "s.label, s.score, s.model FROM articles a LEFT JOIN sentiment s ON s.article_id = a.id"
        )
        params: list = []
        if tickers:
            q += f" WHERE a.ticker IN ({','.join('?' * len(tickers))})"
            params = list(tickers)
        df = pd.read_sql_query(q + " ORDER BY a.published", self.conn, params=params)
        if not df.empty:
            df["published"] = pd.to_datetime(df["published"], utc=True, format="ISO8601")
        return df

    # ---- anomalies + insights -------------------------------------------------------
    def replace_anomalies(self, df: pd.DataFrame) -> int:
        self.conn.execute("DELETE FROM anomalies")
        if not df.empty:
            self.conn.executemany(
                "INSERT INTO anomalies VALUES (?,?,?,?,?,?,?,?)",
                [
                    (r.ticker, pd.Timestamp(r.date).strftime("%Y-%m-%d"), r.kind, float(r.score),
                     r.severity, ",".join(r.detectors), json.dumps(r.metrics), _now())
                    for r in df.itertuples(index=False)
                ],
            )
        self.conn.commit()
        return len(df)

    def load_anomalies(self) -> pd.DataFrame:
        df = pd.read_sql_query("SELECT * FROM anomalies ORDER BY date DESC, score DESC", self.conn)
        if not df.empty:
            df["date"] = pd.to_datetime(df["date"])
            df["metrics"] = df["metrics"].map(json.loads)
            df["detectors"] = df["detectors"].map(lambda s: s.split(",") if s else [])
        return df

    def replace_insights(self, insights: list[Insight]) -> int:
        self.conn.execute("DELETE FROM insights")
        self.conn.executemany(
            "INSERT INTO insights VALUES (?,?,?,?,?,?,?,?,?,?)",
            [
                (i.id, i.ticker, i.date, i.severity, i.title, i.summary, json.dumps(i.tags),
                 json.dumps(i.metrics), json.dumps(i.evidence), _now())
                for i in insights
            ],
        )
        self.conn.commit()
        return len(insights)

    def load_insights(self) -> list[Insight]:
        rows = self.conn.execute("SELECT * FROM insights ORDER BY date DESC").fetchall()
        return [
            Insight(ticker=r["ticker"], date=r["date"], severity=r["severity"], title=r["title"],
                    summary=r["summary"], tags=json.loads(r["tags"]), metrics=json.loads(r["metrics"]),
                    evidence=json.loads(r["evidence"]))
            for r in rows
        ]

    def counts(self) -> dict[str, int]:
        tables = ["prices", "articles", "sentiment", "anomalies", "insights"]
        return {t: self.conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in tables}
