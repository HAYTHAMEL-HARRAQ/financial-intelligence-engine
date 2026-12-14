"""Markdown market brief: a watchlist snapshot plus the latest insights."""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pandas as pd

from .insights import DISCLAIMER
from .models import Insight


def snapshot(features: pd.DataFrame, articles: pd.DataFrame, anomalies: pd.DataFrame) -> pd.DataFrame:
    """One row per ticker: last close, recent returns, volatility, news tone now vs before."""
    rows = []
    for t, f in features.groupby("ticker"):
        f = f.sort_values("date")
        last = f.iloc[-1]
        r = f["ret"]
        a = articles[articles["ticker"] == t] if articles is not None and not articles.empty else pd.DataFrame()
        end = pd.Timestamp(last["date"]).tz_localize("UTC") + pd.Timedelta(days=1)
        def tone(days):
            if a.empty:
                return np.nan, 0
            w = a[(a["published"] > end - pd.Timedelta(days=days)) & (a["published"] <= end)]
            return (w["score"].astype(float).mean() if len(w) else np.nan), len(w)
        tone7, n7 = tone(7)
        tone30, _ = tone(30)
        recent = anomalies[(anomalies["ticker"] == t) &
                           (anomalies["date"] > last["date"] - pd.Timedelta(days=30))] if not anomalies.empty else []
        rows.append({
            "ticker": t, "date": pd.Timestamp(last["date"]).strftime("%Y-%m-%d"),
            "close": round(float(last["close"]), 2),
            "1d %": round((np.exp(r.iloc[-1]) - 1) * 100, 2),
            "5d %": round((np.exp(r.tail(5).sum()) - 1) * 100, 2),
            "20d vol % (ann.)": round(r.tail(20).std() * np.sqrt(252) * 100, 1),
            "news 7d": n7,
            "tone 7d": None if np.isnan(tone7) else round(float(tone7), 2),
            "tone 30d": None if np.isnan(tone30) else round(float(tone30), 2),
            "anomalies 30d": len(recent),
        })
    return pd.DataFrame(rows)


def _md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join("" if pd.isna(v) else str(v) for v in r) + " |")
    return "\n".join(lines)


def render_brief(snap: pd.DataFrame, insights: list[Insight], limit: int = 12,
                 title: str = "Market brief") -> str:
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    out = [f"# {title}", "", f"_Generated {now}. {DISCLAIMER}_", "", "## Watchlist", "",
           _md_table(snap) if not snap.empty else "_No price data yet._", "",
           f"## Key insights ({min(limit, len(insights))} of {len(insights)}, most severe first, shown newest first)", ""]
    if not insights:
        out.append("_No anomalies detected._")
    rank = {"high": 0, "medium": 1, "low": 2}
    picked = sorted(insights, key=lambda i: i.date, reverse=True)
    picked = sorted(picked, key=lambda i: rank.get(i.severity, 3))[:limit]
    picked.sort(key=lambda i: i.date, reverse=True)
    for i in picked:
        out += [f"### {i.date} · {i.title}", "",
                f"**Severity:** {i.severity} · **Tags:** {', '.join(i.tags) or '-'} · "
                f"**Detectors:** {', '.join(i.metrics.get('detectors', []))}", "", i.summary, ""]
        for e in i.evidence:
            out.append(f"- [{e['title']}]({e['url']}) ({e['source']}, {e['published']}, tone {e['sentiment']:+.2f})")
        out.append("")
    return "\n".join(out)
