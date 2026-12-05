# 🇮🇳 AI-Powered Nifty 50 Trend Analyzer

An end-to-end ML/NLP system that scores Indian large-cap stocks (Nifty 50) daily
using **news sentiment (FinBERT) + technical indicators + fundamentals**, trains an
**XGBoost** classifier to estimate P(stock closes up next day), and **backtests**
the resulting strategy against the Nifty 50 index itself using walk-forward
validation, so the result is an honestly evaluated signal, not a backtest-overfit
illusion.

> **Framing matters.** This is a research and portfolio project demonstrating a full
> data, NLP, ML and backtest pipeline. It is not a guaranteed-profit predictor.
> Markets are close to efficient, and the project is designed to be judged on
> backtested performance against a benchmark, not on hype.

---

## What it demonstrates

| Skill area | Where |
|---|---|
| Data engineering | `src/data_fetch.py`, `src/news_fetch.py` |
| NLP (sentiment analysis, transfer learning) | `src/sentiment.py` (FinBERT) |
| Feature engineering (technical analysis) | `src/features.py` |
| ML modeling + leakage-safe evaluation | `src/model.py` (walk-forward CV) |
| Model explainability | `src/explain.py` (SHAP TreeExplainer) |
| Quant backtesting vs. benchmark | `src/backtest.py` |
| Deployment / interactive app | `app.py` (Streamlit) |

## Architecture

```
┌───────────────┐   ┌────────────────┐
│  yfinance     │   │  Free RSS feeds │
│  (OHLCV +     │   │  (Moneycontrol, │
│  fundamentals)│   │  ET, LiveMint)  │
└──────┬────────┘   └──────┬─────────┘
       │                   │
       │            ┌──────▼─────────┐
       │            │  FinBERT       │
       │            │  sentiment     │
       │            └──────┬─────────┘
       │                   │
       └─────────┬─────────┘
                  ▼
        ┌───────────────────┐
        │  Feature table     │  (RSI, MACD, SMA ratios, volatility,
        │  (src/features.py) │   volume change, P/E, sector, sentiment)
        └─────────┬──────────┘
                  ▼
        ┌───────────────────┐
        │  XGBoost classifier │  walk-forward trained
        │  (src/model.py)      │  P(up next day)
        └─────────┬──────────┘
                  ▼
        ┌───────────────────┐        ┌─────────────────────┐
        │  Backtest           │──────▶│  Streamlit dashboard │
        │  (src/backtest.py)  │       │  (app.py)            │
        │  vs. Nifty 50 index │       └─────────────────────┘
        └───────────────────┘
```

## The app refreshes itself

You do not need to run anything manually, locally or in CI, for the deployed
dashboard to show current data. `app.py` checks how long ago the pipeline last
ran; past the configured window (`PIPELINE_REFRESH_HOURS`, 6 hours by default)
a visit to the page triggers a fresh run automatically: new prices, new news,
rescored sentiment, a retrained model and a rerun backtest, cached for the
next visitors. A "Refresh now" button next to the status line forces this on
demand.

This is why the dashboard has two sentiment backends (`config.py`,
`src/sentiment.py`):

| Backend | Used by | Why |
|---|---|---|
| `vader` (default) | The live Streamlit app | Pure Python, no model download, fits comfortably in Streamlit Community Cloud's free-tier memory, scores headlines in milliseconds |
| `finbert` | The GitHub Actions workflow, or a local run with `SENTIMENT_BACKEND=finbert` | A BERT model fine-tuned on financial text; more accurate, but needs `torch` and `transformers` plus about 400MB of weights, better suited to a runner or your own machine than a memory-capped web container |

Both write to the same file layout, so the dashboard reads whichever ran most
recently. The optional heavier dependencies live in a separate file so the
default install stays light:

```bash
# default (vader), what the live app needs
pip install -r requirements.txt

# add FinBERT on top, for local or CI use
pip install -r requirements.txt -r requirements-finbert.txt
SENTIMENT_BACKEND=finbert python scripts/run_pipeline.py
```

One honest limitation: Streamlit Community Cloud's filesystem is not
permanent. Each time the app's container restarts (periodic recycling, a
redeploy, or waking from idle), `data/raw/news/news_master.csv` resets, so the
live app's sentiment reflects whatever RSS feeds returned at the last refresh
rather than weeks of accumulated history. The GitHub Actions workflow still
has a role here: running on a schedule and committing its output back to the
repo builds that longer accumulated history for anyone who wants it, even
though the live dashboard no longer depends on it to show current data.

## Project structure

```
nifty-trend-analyzer/
├── README.md
├── requirements.txt
├── config.py                # Nifty 50 universe, RSS feeds, params
├── app.py                   # Streamlit dashboard
├── src/
│   ├── data_fetch.py        # OHLCV + fundamentals via yfinance
│   ├── news_fetch.py        # RSS scraping + ticker matching
│   ├── sentiment.py         # VADER (default) and FinBERT sentiment scoring
│   ├── features.py          # technical indicators + merge
│   ├── model.py             # XGBoost + walk-forward CV
│   ├── backtest.py          # strategy vs. Nifty 50 index
│   ├── explain.py           # SHAP explainability for daily picks
│   └── pipeline.py          # shared orchestrator, used by app.py and the CLI
├── scripts/
│   └── run_pipeline.py      # runs the pipeline once from the command line
├── data/                    # raw + processed data (gitignored)
├── models/                  # saved model + metrics (gitignored)
└── reports/                 # backtest chart output
```

## Setup

```bash
git clone <your-repo-url> nifty-trend-analyzer
cd nifty-trend-analyzer
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Launch the dashboard

```bash
streamlit run app.py
```

That's the only command needed. On first load the app runs the full pipeline
itself (price and fundamentals fetch, news fetch, sentiment scoring, feature
engineering, model training, backtest), shows a spinner while it does, then
caches the result and reuses it for the configured refresh window (see "The
app refreshes itself" above). A status line under the header shows how long
ago the data last refreshed, with a "Refresh now" button to force an
immediate rerun.

The interface uses a plain, data-journalism-style layout: a KPI band at the
top (today's top pick, walk-forward accuracy, backtest return versus the
index, news coverage), a ranked picks table with inline probability bars and
plain-language SHAP drivers per row, a benchmark comparison chart, and a
per-stock drill-down. No decorative icons or stock photography; the data and
the numbers carry the page.

## Running the pipeline directly (optional)

Useful for debugging a single stage, generating files before a demo, or
running in CI, but not required for the dashboard itself:

```bash
python scripts/run_pipeline.py
```

This runs, in order: price and fundamentals fetch, news fetch, sentiment
scoring, feature engineering, model training (walk-forward metrics printed to
console), and the backtest (prints CAGR, Sharpe, max drawdown and hit-rate
versus the Nifty 50, and saves a chart to `reports/backtest_chart.png`).

## Explainability

Each daily pick comes with a SHAP-based explanation (`src/explain.py`), so
instead of a bare probability the dashboard shows something like:

> Reliance Industries, P(up tomorrow) = 61.2%
> Pushed up mainly by: news sentiment (+0.071), RSI (14-day momentum) (+0.044)

This uses `shap.TreeExplainer`, which computes exact feature attributions for
tree-based models (XGBoost) rather than an approximation, and it is visible
directly in the dashboard under each pick's row.

## Deploying so it's live on krishgupta.in

1. Push this repo to GitHub (keep `data/`, `models/` and `reports/` out of
   git; they're already in `.gitignore`, since the live app generates them
   itself on first load).
2. Go to [share.streamlit.io](https://share.streamlit.io) (Streamlit
   Community Cloud, free), connect your GitHub account, pick this repo, and
   set the main file to `app.py`.
3. Streamlit Cloud gives you a URL like `your-app.streamlit.app`. Link or
   embed that URL from a project card on krishgupta.in.
4. Open the app once after deploying; the first visit triggers the pipeline's
   first run (a minute or two), and every visit after that is instant until
   the refresh window elapses.

No GitHub Actions setup, workflow permissions, or scheduled job is required
for the live dashboard to work or to stay current. The sections below cover
the optional GitHub Actions workflow, which exists only to build a longer
accumulated news history with the higher-accuracy FinBERT backend, for
anyone who wants that on top of what the live app already does on its own.

## Optional: a higher-accuracy scheduled run (GitHub Actions)

The repo includes `.github/workflows/daily_pipeline.yml`, which runs the
full pipeline with the FinBERT sentiment backend Monday to Friday at 18:00
IST (30 minutes after NSE close) and commits the refreshed outputs back to
the repo. This is separate from, and not required by, the live app's own
self-refresh; it exists because a GitHub Actions runner has the memory and
time budget for FinBERT, while the live app intentionally stays on the
lighter VADER backend to fit a free web container.

What it does on each run:

1. Checks out the repo and installs `requirements.txt` plus
   `requirements-finbert.txt`.
2. Caches the FinBERT model weights (`~/.cache/huggingface`) between runs so
   it doesn't redownload about 400MB every time.
3. Runs `scripts/run_pipeline.py` with `SENTIMENT_BACKEND=finbert`.
4. Commits the changed `data/raw/news/news_master.csv`, `data/processed/*.csv`,
   `models/*.pkl`, `models/*.csv` and `reports/*.png` back to the repo, using
   [git-auto-commit-action](https://github.com/stefanzweifel/git-auto-commit-action).

To enable it:

1. Push this repo to GitHub as-is; the workflow is already included.
2. Go to the repo's Settings, then Actions, then General, then Workflow
   permissions, and select "Read and write permissions" (required so the
   workflow can commit back to the repo).
3. No secrets or API keys are needed; yfinance and the RSS feeds are both
   free and keyless. Trigger a run manually any time from the Actions tab
   with "Run workflow".
4. The cron schedule (`30 12 * * 1-5`, UTC) runs Monday to Friday only, since
   markets are closed on weekends.

## Model performance (fill in after your first full run)

| Metric | Value |
|---|---|
| Walk-forward mean accuracy | TBD |
| Walk-forward mean ROC-AUC | TBD |
| Strategy CAGR (backtest) | TBD |
| Nifty 50 CAGR (same period) | TBD |
| Strategy Sharpe | TBD |
| Days strategy beat index | TBD |

Being transparent about modest numbers (for example, beats the index on 53%
of days, with a Sharpe of 0.4 against the index's 0.3) is far more credible
to a reviewer than an unbelievable backtest. If results look too good,
suspect leakage first.

## Possible extensions

- Swap XGBoost for an LSTM or Temporal Fusion Transformer and compare.
- Add options-market signals (India VIX, put-call ratio) as features.
- Expand from Nifty 50 to Nifty 200 for broader coverage.
- Persist accumulated news history across container restarts with a small
  external store (a free-tier database or object storage) instead of the
  local filesystem.

## Disclaimer

This project is for educational and portfolio purposes only. It does not
constitute financial advice. Past backtested performance does not guarantee
future results.

## Author

**Krish Gupta**, BS in Data Science and Applications, IIT Madras
[krishgupta.in](https://krishgupta.in) &middot; [LinkedIn](https://www.linkedin.com/in/krish-gupta-11612327a)


## Production sentiment policy (important)

The primary production classifier and live top-picks ranking now **exclude all sentiment-derived features by default**. Sentiment remains available for exploratory analysis and the same-fold ablation in `models/sentiment_ablation.csv`; do not promote it into the live ranking until timestamped historical news coverage is validated.

The RSS ingestion records raw publication timestamps and an `available_date` (India market-session availability proxy). Articles published at/after 15:30 IST are assigned to the next weekday session; weekends roll forward. This is a conservative weekday proxy, **not an exchange-holiday calendar**. Historical RSS feeds are not a dependable backfill, so current headline sentiment must not be retroactively joined across historical price rows or treated as a historical signal.

Ticker tagging uses boundary-aware aliases, but company-name matching can still produce ambiguous mentions (e.g. generic or shared words). Treat the mapping as a candidate entity association, not verified issuer-level relevance. A robust production feed should supply article-level company/entity IDs and historical publication timestamps, retain immutable ingestion records, and evaluate only articles whose `available_at` precedes the signal cutoff.

Recommended acceptance gate before sentiment can influence production:
- archived timestamped articles with point-in-time availability and holiday-aware NSE session mapping;
- validated issuer/entity resolution and ambiguity rejection;
- coverage audit by ticker/date and deduplication by canonical URL/content hash;
- strictly chronological, purged walk-forward test with realistic execution timing;
- paired ablation showing stable incremental improvement across folds and regimes, net of turnover/transaction costs;
- calibration and drift monitoring, with a feature kill-switch.

Until those conditions are met, sentiment is experimental and excluded from the primary ranking.


## Historical news provider adapter

A provider adapter and normalized append-only archive are included in
`src/historical_news.py`. The optional Alpha Vantage NEWS_SENTIMENT adapter
supports provider time-window query parameters and normalized records, but
does not run by default and does not replace RSS unless configured explicitly.
API access depth, quotas, licensing, and entity metadata depend on the
provider's current plan. Set `ALPHAVANTAGE_API_KEY` in Streamlit Secrets or
your environment; never commit the key.

The adapter records canonical URL/content hashes, publication timestamp,
first-seen timestamp, source, provider ticker/entity metadata, entity-resolution
status, and raw provider payload. It includes a parquet append/dedupe archive.
Session alignment uses the `XNSE` exchange calendar when available and returns
no availability date on calendar failure (fail-closed). This code intentionally
does not claim an Alpha Vantage article's ticker relevance is a stable issuer
identifier; validate provider entity mapping and coverage before production.

This is a framework, not a turnkey paid-data entitlement. Validate provider
historical retention and commercial redistribution terms directly.


Provider note: Alpha Vantage currently documents NEWS_SENTIMENT with time_from/time_to, ticker filtering, and up to 1000 records per request; it marks this endpoint Premium. Verify NSE symbol coverage, retention depth, quotas and licensing with your account before adopting it. Source: https://www.alphavantage.co/documentation/
