"""Export the offline demo run to demo/data.json for the static demo page.

    python -m finintel demo
    python scripts/export_demo.py
"""

import json
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from finintel.config import Settings  # noqa: E402
from finintel.ingest.sample import SAMPLE_BENCHMARK, SAMPLE_COMPANIES  # noqa: E402
from finintel.pipeline import Engine  # noqa: E402

KEEP = ("ret", "excess_ret", "ret_z", "excess_z", "vol_z", "vol_ratio", "market_z",
        "n_articles", "news_tone", "detectors", "kind", "score")


def r(x, n=2):
    return None if x is None or x != x else round(float(x), n)


def main(db: str = "data/demo.db", out: str = "demo/data.json") -> None:
    eng = Engine(replace(Settings(), db_path=ROOT / db, benchmark=SAMPLE_BENCHMARK))
    feats = eng.features()
    counts = eng.store.counts()
    sentiment = eng.store.load_articles()["label"].value_counts().to_dict()
    insights = eng.store.load_insights()
    dates = sorted(feats["date"].dt.strftime("%Y-%m-%d").unique())

    series = {}
    for t, f in feats.groupby("ticker"):
        f = f.sort_values("date")
        series[t] = {
            "name": SAMPLE_COMPANIES[t][0],
            "close": [r(v) for v in f["close"]],
            "volume": [r(v / 1e6, 2) for v in f["volume"]],  # millions of shares
            "tone": [r(v) for v in f["tone_sum"]],
            "news": [int(v) for v in f["n_articles"]],
        }

    items = [{
        "ticker": i.ticker, "date": i.date, "severity": i.severity, "title": i.title,
        "summary": i.summary, "tags": i.tags,
        "metrics": {k: (i.metrics.get(k) if k in ("detectors", "kind")
                        else r(i.metrics.get(k), 4)) for k in KEEP},
        # sample URLs point at example.com, so only the headline facts are exported
        "news": [{"title": e["title"], "published": e["published"], "tone": e["sentiment"]}
                 for e in i.evidence],
    } for i in insights]

    bench = json.loads((ROOT / "docs/benchmark.json").read_text())
    data = {
        "dates": dates, "series": series, "insights": items,
        "stats": {"stock_days": len(feats), "headlines": counts["articles"],
                  "sentiment": sentiment, "anomalies": counts["anomalies"]},
        "benchmark": {"meta": bench["meta"][0], "price": bench["price"], "news": bench["news"][0]},
    }
    path = ROOT / out
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
    print(f"Wrote {path} ({path.stat().st_size / 1024:.0f} KB, {len(items)} insights)")


if __name__ == "__main__":
    main(*sys.argv[1:])
