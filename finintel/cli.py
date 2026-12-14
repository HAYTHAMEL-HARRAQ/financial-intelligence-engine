"""Command line: python -m finintel <command>."""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

from . import __version__
from .config import Settings

DEMO_DB = Path("data/demo.db")


def _settings(args) -> Settings:
    s = Settings.from_env()
    if getattr(args, "db", None):
        s = replace(s, db_path=Path(args.db))
    if getattr(args, "tickers", None):
        s = replace(s, tickers=[t.strip().upper() for t in args.tickers.split(",") if t.strip()])
    if getattr(args, "period", None):
        s = replace(s, price_period=args.period)
    if getattr(args, "news_days", None):
        s = replace(s, news_days=args.news_days)
    if getattr(args, "sentiment", None):
        s = replace(s, sentiment_backend=args.sentiment)
    return s


def _engine(args):
    from .pipeline import Engine

    return Engine(_settings(args))


def cmd_run(args) -> int:
    summary = _engine(args).run(sample=args.sample, use_llm=not args.no_llm)
    print(json.dumps(summary, indent=2))
    return 0


def cmd_demo(args) -> int:
    if DEMO_DB.exists() and not args.keep:
        DEMO_DB.unlink()
    args.db = str(DEMO_DB)
    s = replace(_settings(args), db_path=DEMO_DB, benchmark="MKT")
    from .pipeline import Engine

    summary = Engine(s).run(sample=True, use_llm=not args.no_llm)
    print(json.dumps(summary, indent=2))
    print(f"\nOffline demo on fictional companies. Open the dashboard with:\n"
          f"  FIE_DB={DEMO_DB} streamlit run dashboard/app.py")
    return 0


def cmd_ingest(args) -> int:
    print(json.dumps(_engine(args).ingest(sample=args.sample), indent=2))
    return 0


def cmd_score(args) -> int:
    print(json.dumps(_engine(args).score(), indent=2))
    return 0


def cmd_detect(args) -> int:
    _, anomalies = _engine(args).analyze()
    if anomalies.empty:
        print("No anomalies.")
        return 0
    view = anomalies.assign(ret=anomalies["metrics"].map(lambda m: m.get("ret")),
                            ret_z=anomalies["metrics"].map(lambda m: m.get("ret_z")),
                            vol_z=anomalies["metrics"].map(lambda m: m.get("vol_z")))
    cols = ["date", "ticker", "kind", "severity", "score", "ret", "ret_z", "vol_z", "detectors"]
    print(view.sort_values("date", ascending=False)[cols].head(args.limit).to_string(index=False))
    print(f"\n{len(anomalies)} anomalies stored.")
    return 0


def cmd_insights(args) -> int:
    items = _engine(args).insights(use_llm=not args.no_llm)
    for i in items[: args.limit]:
        print(f"[{i.severity.upper():6}] {i.date} {i.title}\n         {i.summary}\n")
    print(f"{len(items)} insights stored.")
    return 0


def cmd_report(args) -> int:
    path = _engine(args).report(Path(args.out) if args.out else None, limit=args.limit)
    print(f"Wrote {path}")
    return 0


def cmd_status(args) -> int:
    engine = _engine(args)
    print(f"Database: {engine.s.db_path}")
    for k, v in engine.store.counts().items():
        print(f"  {k:10} {v}")
    return 0


def cmd_evaluate(args) -> int:
    from .evaluate import evaluate_detectors, evaluate_sentiment

    if args.sentiment_file:
        res = evaluate_sentiment(args.sentiment_file, args.sentiment or "auto")
        print(f"Model {res['model']} on {res['n']} sentences: accuracy {res['accuracy']:.3f}\n")
        print(res["report"])
        print(res["confusion"].to_string())
        return 0
    s = Settings.from_env()
    res = evaluate_detectors(seeds=args.seeds, z_threshold=args.threshold or s.zscore_threshold,
                             contamination=args.contamination or s.iforest_contamination)
    print(res["meta"].to_string(index=False), "\n")
    fmt = {c: "{:.3f}".format for c in ("precision", "recall", "f1", "recall_event", "recall_market")}
    print(res["price"].to_string(index=False, formatters=fmt), "\n")
    print(res["news"].to_string(index=False, formatters=fmt), "\n")
    print("Robust z-score threshold sweep:")
    print(res["zscore_sweep"].to_string(index=False, formatters=fmt))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w") as fh:
            json.dump({k: v.to_dict(orient="records") for k, v in res.items()}, fh, indent=2)
        print(f"\nSaved {args.out}")
    return 0


def cmd_dashboard(args) -> int:
    app = Path(__file__).resolve().parent.parent / "dashboard" / "app.py"
    return subprocess.call([sys.executable, "-m", "streamlit", "run", str(app)])


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="finintel", description=(
        "Financial Intelligence Engine: collect news and prices, score sentiment, "
        "detect anomalies, explain them. Analysis only, not investment advice."))
    p.add_argument("--version", action="version", version=__version__)
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp, sample=False):
        sp.add_argument("--db", help="SQLite file (default data/finintel.db or $FIE_DB)")
        sp.add_argument("--tickers", help="comma separated, e.g. AAPL,MSFT,NVDA")
        if sample:
            sp.add_argument("--sample", action="store_true", help="use the offline sample market")
        return sp

    sp = common(sub.add_parser("run", help="ingest, score, detect, explain and write the brief"), True)
    sp.add_argument("--period", help="price history, e.g. 6mo, 1y, 2y")
    sp.add_argument("--news-days", type=int, help="how far back to collect news")
    sp.add_argument("--sentiment", choices=["auto", "finbert", "lexicon"])
    sp.add_argument("--no-llm", action="store_true")
    sp.set_defaults(func=cmd_run)

    sp = sub.add_parser("demo", help="full run on the offline sample (no network needed)")
    sp.add_argument("--keep", action="store_true", help="keep the existing demo database")
    sp.add_argument("--sentiment", choices=["auto", "finbert", "lexicon"])
    sp.add_argument("--no-llm", action="store_true")
    sp.set_defaults(func=cmd_demo)

    sp = common(sub.add_parser("ingest", help="download prices and news"), True)
    sp.add_argument("--period")
    sp.add_argument("--news-days", type=int)
    sp.set_defaults(func=cmd_ingest)

    sp = common(sub.add_parser("score", help="score sentiment of new articles"))
    sp.add_argument("--sentiment", choices=["auto", "finbert", "lexicon"])
    sp.set_defaults(func=cmd_score)

    sp = common(sub.add_parser("detect", help="find anomalies"))
    sp.add_argument("--limit", type=int, default=25)
    sp.set_defaults(func=cmd_detect)

    sp = common(sub.add_parser("insights", help="explain anomalies with the news around them"))
    sp.add_argument("--limit", type=int, default=10)
    sp.add_argument("--no-llm", action="store_true")
    sp.set_defaults(func=cmd_insights)

    sp = common(sub.add_parser("report", help="write the markdown brief"))
    sp.add_argument("--out")
    sp.add_argument("--limit", type=int, default=12)
    sp.set_defaults(func=cmd_report)

    common(sub.add_parser("status", help="row counts in the database")).set_defaults(func=cmd_status)

    sp = sub.add_parser("evaluate", help="benchmark the detectors (or sentiment on a labelled file)")
    sp.add_argument("--seeds", type=int, default=20)
    sp.add_argument("--out", help="save results as JSON")
    sp.add_argument("--threshold", type=float, help="z-score threshold (default 3.5)")
    sp.add_argument("--contamination", type=float, help="isolation forest contamination (default 0.03)")
    sp.add_argument("--sentiment-file", help="CSV text,label or Financial PhraseBank .txt")
    sp.add_argument("--sentiment", choices=["auto", "finbert", "lexicon"])
    sp.set_defaults(func=cmd_evaluate)

    sub.add_parser("dashboard", help="open the Streamlit dashboard").set_defaults(func=cmd_dashboard)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(levelname)s %(name)s: %(message)s")
    try:
        return args.func(args)
    except RuntimeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
