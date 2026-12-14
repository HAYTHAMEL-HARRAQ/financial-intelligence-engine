"""Render docs/demo_chart.png from the demo database (run `python -m finintel demo` first)."""

import sys
from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from finintel.config import Settings  # noqa: E402
from finintel.pipeline import Engine  # noqa: E402

ticker = sys.argv[1] if len(sys.argv) > 1 else "NOVA"
eng = Engine(replace(Settings(), db_path=Path("data/demo.db"), benchmark="MKT"))
f = eng.features()
f = f[f["ticker"] == ticker]
an = eng.store.load_anomalies()
an = an[(an["ticker"] == ticker) & (an["kind"] != "news")].merge(f[["date", "close"]], on="date")
colors = {"high": "#d62728", "medium": "#ff7f0e", "low": "#9e9e9e"}

fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(11, 7), sharex=True,
                                    gridspec_kw={"height_ratios": [3, 1, 1.2]})
ax1.plot(f["date"], f["close"], color="#1f77b4", lw=1.4)
for sev in ("high", "medium", "low"):
    g = an[an["severity"] == sev]
    ax1.scatter(g["date"], g["close"], s=55, color=colors[sev], label=f"{sev} anomaly", zorder=3,
                edgecolor="white")
ax1.legend(loc="upper left", frameon=False)
ax1.set_title(f"{ticker} (fictional company, offline sample market): price, volume and news tone")
ax2.bar(f["date"], f["volume"], color="#8c9eff", width=1.0)
ax2.set_ylabel("volume")
ax3.bar(f["date"], f["tone_sum"], color=["#2ca02c" if v >= 0 else "#d62728" for v in f["tone_sum"]], width=1.0)
ax3.set_ylabel("news tone")
for ax in (ax1, ax2, ax3):
    ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
out = Path("docs/demo_chart.png")
out.parent.mkdir(exist_ok=True)
fig.savefig(out, dpi=130)
print(f"Wrote {out}")
