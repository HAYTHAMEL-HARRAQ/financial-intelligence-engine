# Financial Intelligence Engine

Collects financial news and daily market data, scores the tone of every
headline, flags unusual days in price, volume and news flow, and explains each
one with the stories around it. Runs locally and for free: no paid API, no key
required.

> Automated analysis of public news and price data for information and
> research. Not investment advice.

![Demo chart: price with detected anomalies, volume and daily news tone](docs/demo_chart.png)

## What it does

```text
$ python -m finintel insights      # one entry from the output
[HIGH  ] 2026-12-01 NOVA rose 17.1% on 10.0x its usual volume
         NOVA rose 17.1% on 01 Dec 2026 on 10.0x its usual volume (robust z-score +7.8).
         After removing the market effect it is still extreme (market-adjusted move +16.8%),
         so it is company-specific. News since the previous close is positive (average
         tone +0.56), consistent with the move.
```

*(Output from the offline demo, which runs on fictional companies.)*

For every flagged day the engine answers four questions:

1. **How unusual was it?** Robust z-scores of the return, the market-adjusted
   return and the volume, plus an Isolation Forest score.
2. **Was it the market or the company?** The move is compared with a benchmark
   (SPY by default) using a rolling beta.
3. **Is there news behind it?** Headlines published since the previous close
   are linked to the move and their tone is checked against its direction:
   confirmed, divergent, or no news at all.
4. **Is the news ahead of the price?** Bursts of stories or sharp tone swings
   are flagged even when the price has not moved.

## Architecture

```mermaid
flowchart LR
    subgraph Sources["Free sources"]
        YF[yfinance<br/>daily OHLCV]
        Y[Yahoo Finance RSS]
        G[Google News RSS]
        GD[GDELT DOC 2.0 API]
    end
    subgraph Engine["finintel"]
        I[ingest] --> DB[(SQLite)]
        DB --> S[sentiment<br/>FinBERT or finance-tuned VADER]
        S --> DB
        DB --> F[features<br/>robust z, beta, news flow]
        F --> D[detectors<br/>z-score · Isolation Forest · news]
        D --> L[insights<br/>link news, classify, explain]
        L -. optional .-> LLM[free LLM<br/>Gemini · Groq · Ollama]
        L --> DB
    end
    YF & Y & G & GD --> I
    DB --> CLI[CLI + markdown brief]
    DB --> UI[Streamlit dashboard]
```

| Stage | Module | Notes |
|---|---|---|
| Prices | `finintel/ingest/prices.py` | `yfinance`, normalised to one long table, watchlist plus benchmark |
| News | `finintel/ingest/news.py` | Yahoo Finance RSS per ticker, Google News RSS on the company name, GDELT (about 3 months of history). A failing source is logged and skipped. Headlines are de-duplicated across feeds |
| Store | `finintel/storage.py` | One SQLite file: prices, articles, sentiment, anomalies, insights |
| Sentiment | `finintel/sentiment/` | [FinBERT](https://huggingface.co/ProsusAI/finbert) when `torch` and `transformers` are installed; otherwise VADER with about 100 finance terms added and generic words like "share" neutralised |
| Features | `finintel/anomaly/features.py` | Log return, gap, range, volume, rolling beta, market-adjusted return, daily news count and tone. Every baseline uses only the past |
| Detection | `finintel/anomaly/detectors.py` | Robust z-score, Isolation Forest per ticker, news-burst detector; severity from how many agree |
| Insights | `finintel/insights/` | Links news to each anomaly and writes the explanation (templates, or a free LLM if configured) |
| Output | `finintel/report.py`, `dashboard/app.py` | Markdown brief and a Streamlit dashboard |

## Quick start

```bash
git clone https://github.com/HAYTHAMEL-HARRAQ/financial-intelligence-engine
cd financial-intelligence-engine
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m finintel demo                # offline: fictional market, no network needed
streamlit run dashboard/app.py         # opens the demo database
```

Live data:

```bash
cp .env.example .env                   # pick tickers, benchmark, sources
python -m finintel run --tickers AAPL,MSFT,NVDA,TSLA
streamlit run dashboard/app.py
```

`run` downloads a year of prices and 30 days of news, scores the new
headlines, detects anomalies, builds insights and writes `reports/brief_<date>.md`.
Running it again only adds what is new.

Each step also runs on its own:

```bash
python -m finintel ingest --tickers AAPL,NVDA --period 2y --news-days 60
python -m finintel score --sentiment finbert
python -m finintel detect
python -m finintel insights --limit 10
python -m finintel report --out reports/today.md
python -m finintel status
python -m finintel evaluate --seeds 20            # detector benchmark (below)
```

### Better sentiment with FinBERT (optional)

```bash
pip install -r requirements-finbert.txt --extra-index-url https://download.pytorch.org/whl/cpu
python -m finintel score --sentiment finbert
```

The first call downloads the model (about 440 MB). With `FIE_SENTIMENT=auto`
(the default) the engine uses FinBERT when it can load it and falls back to the
lexicon otherwise. To measure either model on labelled data, for example the
[Financial PhraseBank](https://huggingface.co/datasets/takala/financial_phrasebank):

```bash
python -m finintel evaluate --sentiment-file Sentences_AllAgree.txt --sentiment finbert
```

### LLM-written insights (optional)

Set `LLM_PROVIDER` to `gemini` or `groq` (free tiers, add the key) or `ollama`
(local). The model only rewrites the explanation from the facts and headlines
it is given and is told never to predict or recommend. Without a provider, or if
a call fails, the template text is used.

### Docker

```bash
docker build -t finintel .                       # add --build-arg WITH_FINBERT=1 for FinBERT
docker run --rm -v $PWD/data:/app/data finintel python -m finintel demo
docker run --rm -p 8501:8501 -v $PWD/data:/app/data -e FIE_DB=data/demo.db finintel
# or: docker compose up dashboard  /  docker compose run --rm engine
```

## How detection works

**Robust z-score.** Each day is compared with the previous 40 trading days
using the median and the median absolute deviation instead of the mean and
standard deviation. One big event then does not inflate the baseline and hide
the next one. The day is flagged when the return, the market-adjusted return or
the volume is 3.5 robust deviations away. The threshold is 3.5 rather than 3
because returns have fat tails (see the sweep below).

**Isolation Forest.** Fitted per ticker on the five price features together
(return, market-adjusted return, volume, intraday range, opening gap). It
catches unusual combinations, such as a big gap on heavy volume, where no
single number crosses its threshold. Note: it is fitted on the whole history
at once, which suits analysis of past events; a production alerting system
would refit on a rolling window.

**News detector.** News counts are small integers, so the burst score uses a
Poisson-style scale. A day is flagged when the number of stories or the total
tone jumps well above its recent level.

**Severity.** High when both price detectors agree and the move is strong,
medium when they agree or the move is backed by a news burst, low otherwise.
The day after a flagged move is tagged *follow-through*.

**News timing.** US markets close at 21:00 UTC, so an article published after
the close counts for the next session, and weekend news rolls to Monday. Only
news published since the previous close is used to confirm or contradict a move.

## Results

### Detector benchmark (simulated markets with planted events)

Real market data has no list of "true" anomalies, so the detectors are measured
on simulated markets where the events are known. The simulator
(`finintel/ingest/sample.py`) is not trivial: returns follow GARCH(1,1) with
Student-t shocks (fat tails and volatility clusters), stocks share a market
factor, volume rises with absolute returns, and every stock also has ordinary
news flow and rumour days. Each market has 4 stocks over 252 days with 5
company events per stock, 2 market-wide selloffs and 2 rumour days (news
without a price move).

`python -m finintel evaluate --seeds 20` (20 markets, 16,160 stock-days scored,
560 price events, 160 rumour days; the day after each event is excluded since
heavy follow-through volume there is real):

| Method | Precision | Recall | F1 | Recall, company events | Recall, market selloffs |
|---|---|---|---|---|---|
| Naive 3-sigma on raw returns* | 0.879 | 0.716 | 0.789 | 0.985 | 0.044 |
| Robust z-score | 0.579 | 0.938 | 0.716 | 1.000 | 0.781 |
| Isolation Forest | 0.801 | 0.793 | 0.797 | 0.990 | 0.300 |
| z-score OR forest | 0.568 | 0.939 | 0.708 | 1.000 | 0.788 |
| **z-score AND forest** (= high/medium severity) | **0.828** | 0.791 | **0.809** | 0.990 | 0.294 |
| News detector (on rumour days) | 0.599 | 0.887 | 0.715 | | |

\* The naive baseline uses the standard deviation of the whole year, so it
looks into the future. It still misses almost every market-wide selloff,
because a 5% market drop is not extreme for a single volatile stock in raw
terms. The robust z-score catches 78% of them through the volume spike.

What this shows: the z-score is the high-recall net (nothing company-specific
gets through), and requiring the Isolation Forest to agree removes most false
alarms. That is why severity is built on agreement. Threshold sweep for the
z-score alone:

| Threshold | 3.0 | 3.5 | 4.0 | 4.5 | 5.0 |
|---|---|---|---|---|---|
| Precision | 0.443 | 0.579 | 0.697 | 0.758 | 0.792 |
| Recall | 0.963 | 0.938 | 0.923 | 0.882 | 0.829 |

Full numbers: [`docs/benchmark.json`](docs/benchmark.json). These are results
on simulated data; they show how the detectors behave and compare, not how
often real markets misbehave.

### Offline demo run

`python -m finintel demo` on the default sample (seed 7, 4 fictional stocks,
252 days, 799 headlines) stores 1,260 price rows, scores all 799 headlines
(361 positive, 331 neutral, 107 negative with the lexicon model) and produces
68 insights: 24 high, 10 medium and 34 low severity. 29 moves are confirmed by
same-direction news, 10 are tagged market-wide, 16 are news bursts without a
price move, and 8 moves had no news at all.

## Project layout

```
finintel/
  ingest/      prices.py (yfinance) · news.py (Yahoo, Google News, GDELT) · sample.py (simulator)
  sentiment/   finbert.py · lexicon.py (finance-tuned VADER)
  anomaly/     features.py · detectors.py
  insights/    news linking, context, explanations
  pipeline.py  Engine: ingest -> score -> analyze -> insights -> report
  evaluate.py  detector benchmark, sentiment evaluation
  cli.py · report.py · storage.py · llm.py · config.py
dashboard/app.py   Streamlit
tests/             24 tests: parsers on saved feeds, no-look-ahead checks, detectors, pipeline, CLI, dashboard
```

## Limitations

- Daily data only, so intraday spikes that revert by the close are invisible.
- News relevance is matched by ticker and company name; a story that merely
  mentions a company counts the same as one about it.
- Free sources have limits: Yahoo's RSS covers a few days, Google News RSS up
  to 30, GDELT about 3 months and it rate-limits heavy use. Use them within
  their terms.
- The lexicon model is fast but shallow (no negation scope beyond VADER's
  rules, no context). FinBERT is the better choice when you can install it.

## License

MIT
