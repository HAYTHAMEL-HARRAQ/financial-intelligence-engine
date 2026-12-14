"""Turn anomalies into insights: link each one to the news around it, classify
the context (market-wide or company-specific, confirmed by news or not), and
write a short explanation. Analysis only, never a buy or sell signal."""

from __future__ import annotations

import logging
from datetime import timedelta

import numpy as np
import pandas as pd

from ..models import Insight

log = logging.getLogger(__name__)

DISCLAIMER = ("Automated analysis of public news and price data for information and research. "
              "Not investment advice.")

LLM_SYSTEM = (
    "You are a careful financial analyst. Using only the facts given, write 2 or 3 plain sentences "
    "explaining what happened and what news, if any, lines up with it. Do not speculate beyond the "
    "evidence, do not predict prices and never recommend buying or selling."
)


def link_news(articles: pd.DataFrame, ticker: str, day: pd.Timestamp, top: int = 3,
              before_days: int = 3) -> list[dict]:
    """Articles about `ticker` from a few days before `day` up to that session's close,
    ranked by how strong their tone is and how close they are to the move."""
    if articles is None or articles.empty:
        return []
    day = pd.Timestamp(day)
    start = (day - timedelta(days=before_days)).tz_localize("UTC")
    end = (day + timedelta(hours=21)).tz_localize("UTC")  # up to the US close of that day
    a = articles[(articles["ticker"] == ticker) & (articles["published"] >= start)
                 & (articles["published"] <= end)].copy()
    if a.empty:
        return []
    a["score"] = a["score"].astype(float).fillna(0.0)
    hours_away = (end - a["published"]).dt.total_seconds() / 3600
    a["rank"] = (a["score"].abs() + 0.2) * np.exp(-hours_away / 48)
    a = a.sort_values("rank", ascending=False).drop_duplicates("title").head(top)
    return [
        {"title": r.title, "source": r.source, "url": r.url,
         "published": r.published.strftime("%Y-%m-%d %H:%M UTC"),
         "sentiment": round(float(r.score), 3), "label": r.label or "unscored"}
        for r in a.itertuples(index=False)
    ]


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{(np.exp(x) - 1) * 100:+.1f}%"


def build_insights(anomalies: pd.DataFrame, articles: pd.DataFrame, watchlist: list[str],
                   z_threshold: float = 3.0, llm=None) -> list[Insight]:
    if anomalies is None or anomalies.empty:
        return []
    an = anomalies.copy()
    an["date"] = pd.to_datetime(an["date"])
    priced = an[an["kind"] != "news"]
    # how many names made a flagged move in each direction that day
    sign = priced["metrics"].map(lambda m: 1 if (m.get("ret") or 0) > 0 else -1)
    moving = priced.assign(sign=sign).groupby(["date", "sign"])["ticker"].nunique()

    flagged = set(zip(priced["ticker"], priced["date"]))  # earlier price moves only
    insights = []
    for r in an.itertuples(index=False):
        m = r.metrics
        evidence = link_news(articles, r.ticker, r.date)
        # Only news published after the previous close can explain today's move.
        prev_close = (r.date - pd.offsets.BDay(1)).strftime("%Y-%m-%d") + " 21:00 UTC"
        fresh = [e["sentiment"] for e in evidence if e["published"] >= prev_close]
        tone = float(np.mean(fresh)) if fresh else None
        ret = m.get("ret")
        tags: list[str] = []
        follow_through = (r.ticker, r.date - pd.offsets.BDay(1)) in flagged

        market_z = m.get("market_z")
        company_specific = abs(m.get("excess_z") or 0) >= z_threshold
        n_same_way = int(moving.get((r.date, 1 if (ret or 0) > 0 else -1), 0))
        market_wide = (market_z is not None and abs(market_z) >= z_threshold) or (
            not company_specific and n_same_way >= 2 and n_same_way / max(len(watchlist), 1) >= 0.5)
        if market_wide:
            tags.append("market-wide")
        if company_specific:
            tags.append("company-specific")
        if (m.get("vol_ratio") or 0) >= 2:
            tags.append("heavy-volume")

        if r.kind == "news":
            n = int(m.get("n_articles") or 0)
            tone_txt = f"{m['sent_mean']:+.2f}" if m.get("sent_mean") is not None else "n/a"
            title = f"{r.ticker}: unusual news flow ({n} stories, average tone {tone_txt}), price {_pct(ret)}"
            tags.append("news-only")
            body = (f"{r.ticker} had {n} stories on {r.date:%d %b %Y}, well above its usual pace, "
                    f"while the stock moved {_pct(ret)}. News is moving ahead of the price, "
                    "which can mean a delayed reaction or a story the market is discounting.")
        else:
            up = (ret or 0) > 0
            direction = "rose" if up else "fell"
            tags.append("up" if up else "down")
            size = f"{abs(np.exp(ret or 0) - 1) * 100:.1f}%"  # ret is a log return
            vol_txt = f" on {m['vol_ratio']:.1f}x its usual volume" if m.get("vol_ratio") else ""
            title = f"{r.ticker} {direction} {size}{vol_txt}"
            parts = [f"{r.ticker} {direction} {size} on {r.date:%d %b %Y}{vol_txt} "
                     f"(robust z-score {m.get('ret_z') or 0:+.1f})."]
            if market_wide and not company_specific:
                parts.append("The move tracks a broad market swing rather than company news "
                             f"(market-adjusted z {m.get('excess_z') or 0:+.1f}).")
            elif company_specific and market_wide:
                parts.append(f"The whole market moved that day, but this stock moved far more "
                             f"(market-adjusted move {_pct(m.get('excess_ret'))}).")
            elif company_specific:
                parts.append(f"After removing the market effect it is still extreme "
                             f"(market-adjusted move {_pct(m.get('excess_ret'))}), so it is company-specific.")
            if follow_through:
                tags.append("follow-through")
                parts.append("It comes the session after another flagged move, so it is likely "
                             "follow-through trading on the same story.")
            elif tone is None:
                tags.append("no-news")
                parts.append("No news was published since the previous close; filings, sector peers "
                             "or the wider market are the next places to look.")
            elif np.sign(tone) == np.sign(ret or 0) and abs(tone) >= 0.15:
                tags.append("news-confirmed")
                parts.append(f"News since the previous close is {'positive' if tone > 0 else 'negative'} "
                             f"(average tone {tone:+.2f}), consistent with the move.")
            elif abs(tone) >= 0.15:
                tags.append("divergence")
                parts.append(f"News since the previous close leans {'positive' if tone > 0 else 'negative'} "
                             f"(average tone {tone:+.2f}), against the direction of the move: a divergence worth checking.")
            else:
                parts.append("News since the previous close is mostly neutral in tone.")
            body = " ".join(parts)

        if llm is not None:
            written = _llm_summary(llm, r.ticker, r.date, title, body, evidence)
            if written:
                body = written
                tags.append("llm")
        insights.append(Insight(ticker=r.ticker, date=f"{r.date:%Y-%m-%d}", severity=r.severity,
                                title=title, summary=body, tags=tags,
                                metrics={**m, "detectors": list(r.detectors), "kind": r.kind,
                                         "score": round(float(r.score), 3), "news_tone": tone},
                                evidence=evidence))
    order = {"high": 0, "medium": 1, "low": 2}
    insights.sort(key=lambda i: (i.date, -order.get(i.severity, 3)), reverse=True)
    return insights


def _llm_summary(llm, ticker, day, title, facts, evidence) -> str | None:
    lines = "\n".join(f"- {e['published']} | {e['source']} | tone {e['sentiment']:+.2f} | {e['title']}"
                      for e in evidence) or "- none found"
    prompt = f"Ticker: {ticker}\nDate: {day:%Y-%m-%d}\nEvent: {title}\nFacts: {facts}\nNews:\n{lines}"
    try:
        return llm.complete(prompt, LLM_SYSTEM)
    except Exception as exc:
        log.warning("LLM summary failed for %s %s, keeping the template text: %s", ticker, day, exc)
        return None
