"""Streamlit dashboard: streamlit run dashboard/app.py  (set FIE_DB to pick the database)."""

from __future__ import annotations

import os
import sys
from dataclasses import replace
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from finintel.config import Settings  # noqa: E402
from finintel.insights import DISCLAIMER  # noqa: E402
from finintel.pipeline import Engine  # noqa: E402
from finintel.report import snapshot  # noqa: E402

SEVERITY_COLOR = {"high": "#d62728", "medium": "#ff7f0e", "low": "#9e9e9e"}

st.set_page_config(page_title="Financial Intelligence Engine", page_icon="📈", layout="wide")


def default_db() -> str:
    env = os.environ.get("FIE_DB")
    if env:
        return env
    for p in ("data/finintel.db", "data/demo.db"):
        if Path(p).exists():
            return p
    return "data/finintel.db"


db_path = st.sidebar.text_input("Database", default_db())
settings = replace(Settings.from_env(), db_path=Path(db_path))


@st.cache_data(show_spinner=False)
def load(db: str, mtime: float):
    engine = Engine(replace(settings, db_path=Path(db)))
    prices = engine.store.load_prices()
    if prices.empty:
        return None
    feats = engine.features()
    articles = engine.store.load_articles()
    anomalies = engine.store.load_anomalies()
    insights = engine.store.load_insights()
    snap = snapshot(feats, articles, anomalies)
    return feats, articles, anomalies, insights, snap


st.title("Financial Intelligence Engine")
st.caption(DISCLAIMER)

if not Path(db_path).exists():
    st.info("No database yet. Run `python -m finintel run` for live data or `python -m finintel demo` "
            "for the offline sample, then reload.")
    st.stop()

with st.sidebar:
    st.markdown("**Pipeline**")
    if st.button("Re-run analysis", help="Score new articles, detect anomalies, rebuild insights. No network."):
        with st.spinner("Analysing..."):
            eng = Engine(settings)
            eng.score()
            eng.analyze()
            eng.insights()
        st.cache_data.clear()
    if st.button("Fetch latest data", help="Download prices and news for the configured tickers."):
        with st.spinner("Downloading prices and news..."):
            Engine(settings).run()
        st.cache_data.clear()

data = load(db_path, Path(db_path).stat().st_mtime)
if data is None:
    st.warning("The database has no prices yet.")
    st.stop()
feats, articles, anomalies, insights, snap = data

tickers = sorted(feats["ticker"].unique())
ticker = st.sidebar.selectbox("Ticker", tickers)
severities = st.sidebar.multiselect("Severity", ["high", "medium", "low"], default=["high", "medium"])
f = feats[feats["ticker"] == ticker].sort_values("date")
lo, hi = f["date"].min().date(), f["date"].max().date()
start, end = st.sidebar.slider("Period", min_value=lo, max_value=hi, value=(lo, hi))
f = f[(f["date"].dt.date >= start) & (f["date"].dt.date <= end)]

row = snap[snap["ticker"] == ticker].iloc[0]
c = st.columns(5)
c[0].metric("Last close", f"{row['close']:,.2f}", f"{row['1d %']:+.2f}%")
c[1].metric("5-day", f"{row['5d %']:+.2f}%")
c[2].metric("20d volatility (ann.)", f"{row['20d vol % (ann.)']:.1f}%")
c[3].metric("News tone 7d", "n/a" if pd.isna(row["tone 7d"]) else f"{row['tone 7d']:+.2f}",
            None if pd.isna(row["tone 7d"]) or pd.isna(row["tone 30d"])
            else f"{row['tone 7d'] - row['tone 30d']:+.2f} vs 30d")
c[4].metric("Anomalies, last 30d", int(row["anomalies 30d"]))

an = anomalies[(anomalies["ticker"] == ticker) & anomalies["severity"].isin(severities)] if not anomalies.empty else anomalies
an = an[(an["date"].dt.date >= start) & (an["date"].dt.date <= end)] if not an.empty else an

fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.04,
                    row_heights=[0.55, 0.2, 0.25],
                    subplot_titles=("Close and detected anomalies", "Volume", "Daily news tone (sum) and article count"))
fig.add_trace(go.Scatter(x=f["date"], y=f["close"], name="Close", line=dict(color="#1f77b4")), row=1, col=1)
if not an.empty:
    pts = an.merge(f[["date", "close"]], on="date")
    for sev, g in pts.groupby("severity"):
        fig.add_trace(go.Scatter(
            x=g["date"], y=g["close"], mode="markers", name=f"{sev} anomaly",
            marker=dict(size=11, color=SEVERITY_COLOR[sev], line=dict(width=1, color="white")),
            text=g["kind"] + " · " + g["detectors"].map(", ".join), hoverinfo="text+x"), row=1, col=1)
fig.add_trace(go.Bar(x=f["date"], y=f["volume"], name="Volume", marker_color="#8c9eff"), row=2, col=1)
fig.add_trace(go.Bar(x=f["date"], y=f["tone_sum"], name="News tone",
                     marker_color=["#2ca02c" if v >= 0 else "#d62728" for v in f["tone_sum"]]), row=3, col=1)
fig.add_trace(go.Scatter(x=f["date"], y=f["n_articles"], name="Articles", mode="lines",
                         line=dict(color="#555", dash="dot")), row=3, col=1)
fig.update_layout(height=720, margin=dict(l=10, r=10, t=40, b=10), legend=dict(orientation="h", y=-0.05))
st.plotly_chart(fig, width="stretch")

tab1, tab2, tab3, tab4 = st.tabs(["Insights", "All tickers", "News", "Watchlist"])
with tab1:
    items = [i for i in insights if i.ticker == ticker and i.severity in severities
             and start <= pd.Timestamp(i.date).date() <= end]
    if not items:
        st.write("No insights for this selection.")
    for i in items[:30]:
        with st.expander(f"{i.date} · {i.severity.upper()} · {i.title}", expanded=i.severity == "high"):
            st.write(i.summary)
            st.caption("Tags: " + ", ".join(i.tags) + " · Detectors: " + ", ".join(i.metrics.get("detectors", [])))
            for e in i.evidence:
                st.markdown(f"- [{e['title']}]({e['url']}) · {e['source']} · {e['published']} · tone {e['sentiment']:+.2f}")
with tab2:
    rows = [{"date": i.date, "ticker": i.ticker, "severity": i.severity, "insight": i.title,
             "tags": ", ".join(i.tags)} for i in insights if i.severity in severities]
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
with tab3:
    a = articles[articles["ticker"] == ticker].sort_values("published", ascending=False)
    st.dataframe(a[["published", "title", "source", "label", "score", "url"]].head(300),
                 width="stretch", hide_index=True,
                 column_config={"url": st.column_config.LinkColumn("link"),
                                "score": st.column_config.NumberColumn("tone", format="%.2f")})
with tab4:
    st.dataframe(snap, width="stretch", hide_index=True)
