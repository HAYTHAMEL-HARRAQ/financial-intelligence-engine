"""Financial news from free, keyless public feeds.

* yahoo  - Yahoo Finance headline RSS per ticker (last few days)
* google - Google News RSS search on the company name (last N days)
* gdelt  - GDELT DOC 2.0 API, global news index going back about 3 months

Each source is split into fetch (network) and parse (pure function) so the
parsers can be tested on saved fixtures.
"""

from __future__ import annotations

import logging
import re
import time
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from urllib.parse import quote_plus

import requests

from ..config import company_name
from ..models import Article, utc

log = logging.getLogger(__name__)

USER_AGENT = "finintel/0.1 (+https://github.com/HAYTHAMEL-HARRAQ)"
TIMEOUT = 20


# ---- parsers ------------------------------------------------------------------------
def _entry_time(entry) -> datetime | None:
    for key in ("published_parsed", "updated_parsed"):
        st = entry.get(key)
        if st:
            return datetime(*st[:6], tzinfo=timezone.utc)
    for key in ("published", "updated"):
        if entry.get(key):
            try:
                return utc(parsedate_to_datetime(entry[key]))
            except (TypeError, ValueError):
                pass
    return None


def _clean(text: str) -> str:
    text = re.sub(r"<[^>]+>", " ", text or "")
    return re.sub(r"\s+", " ", text).strip()


def parse_rss(content: bytes | str, ticker: str, provider: str) -> list[Article]:
    import feedparser

    feed = feedparser.parse(content)
    out = []
    for e in feed.entries:
        published = _entry_time(e)
        title = _clean(e.get("title", ""))
        if not published or not title:
            continue
        source = ""
        if isinstance(e.get("source"), dict):
            source = e["source"].get("title", "")
        if provider == "google":
            # Google News appends " - Publisher" to every title.
            m = re.match(r"^(.*) - ([^-]{2,60})$", title)
            if m:
                title, source = m.group(1).strip(), source or m.group(2).strip()
            summary = ""  # Google's description just repeats the title as HTML
        else:
            summary = _clean(e.get("summary", ""))
        out.append(Article(ticker=ticker.upper(), title=title, url=e.get("link", ""),
                           published=published, source=source or provider, provider=provider,
                           summary=summary))
    return out


def parse_gdelt(payload: dict, ticker: str) -> list[Article]:
    out = []
    for a in payload.get("articles", []) or []:
        title = _clean(a.get("title", ""))
        seen = a.get("seendate", "")
        if not title or not seen:
            continue
        try:
            published = datetime.strptime(seen, "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc)
        except ValueError:
            continue
        out.append(Article(ticker=ticker.upper(), title=title, url=a.get("url", ""),
                           published=published, source=a.get("domain", "gdelt"), provider="gdelt"))
    return out


# ---- fetchers -----------------------------------------------------------------------
def _get(url: str, session: requests.Session) -> requests.Response:
    resp = session.get(url, headers={"User-Agent": USER_AGENT}, timeout=TIMEOUT)
    resp.raise_for_status()
    return resp


def fetch_yahoo(ticker: str, session: requests.Session, days: int) -> list[Article]:
    url = f"https://feeds.finance.yahoo.com/rss/2.0/headline?s={quote_plus(ticker)}&region=US&lang=en-US"
    return parse_rss(_get(url, session).content, ticker, "yahoo")


def fetch_google(ticker: str, session: requests.Session, days: int) -> list[Article]:
    query = quote_plus(f'"{company_name(ticker)}" stock when:{min(days, 30)}d')
    url = f"https://news.google.com/rss/search?q={query}&hl=en-US&gl=US&ceid=US:en"
    return parse_rss(_get(url, session).content, ticker, "google")


def fetch_gdelt(ticker: str, session: requests.Session, days: int) -> list[Article]:
    end = datetime.now(timezone.utc)
    start = end - timedelta(days=min(days, 90))
    name = company_name(ticker)
    query = quote_plus(f'"{name}" (stock OR shares OR earnings) sourcelang:english')
    url = (
        "https://api.gdeltproject.org/api/v2/doc/doc?mode=artlist&format=json&maxrecords=250"
        f"&sort=datedesc&query={query}"
        f"&startdatetime={start:%Y%m%d%H%M%S}&enddatetime={end:%Y%m%d%H%M%S}"
    )
    resp = _get(url, session)
    try:
        payload = resp.json()
    except ValueError:  # GDELT answers plain text for bad or too-short queries
        log.warning("GDELT returned no JSON for %s: %s", ticker, resp.text[:120])
        return []
    return parse_gdelt(payload, ticker)


SOURCES = {"yahoo": fetch_yahoo, "google": fetch_google, "gdelt": fetch_gdelt}


def fetch_news(tickers: list[str], sources: list[str], days: int = 30,
               session: requests.Session | None = None, pause: float = 1.0) -> list[Article]:
    """Collect articles for every ticker from every source. A failing source is
    logged and skipped, so one outage never stops the run."""
    session = session or requests.Session()
    cutoff = datetime.now(timezone.utc) - timedelta(days=days)
    seen: set[tuple[str, str]] = set()
    out: list[Article] = []
    for ticker in tickers:
        for name in sources:
            fetch = SOURCES.get(name)
            if fetch is None:
                log.warning("Unknown news source %r (known: %s)", name, ", ".join(SOURCES))
                continue
            try:
                items = fetch(ticker, session, days)
            except Exception as exc:  # network errors, HTTP errors, parse errors
                log.warning("%s news for %s failed: %s", name, ticker, exc)
                continue
            kept = 0
            for a in items:
                key = (a.ticker, re.sub(r"\W+", " ", a.title.lower()).strip())
                if a.published < cutoff or key in seen:
                    continue  # too old, or the same headline from another feed
                seen.add(key)
                out.append(a)
                kept += 1
            log.info("%-6s %-6s %3d articles", name, ticker, kept)
            time.sleep(pause)  # be polite to free endpoints
    return out
