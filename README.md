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
│   ├── sentiment.py         # FinBERT scoring
│   ├── features.py          # technical indicators + merge
│   ├── model.py             # XGBoost + walk-forward CV
│   └── backtest.py          # strategy vs. Nifty 50 index
│   └── explain.py           # SHAP explainability for daily picks
├── scripts/
│   └── run_pipeline.py      # runs steps 1-6 end to end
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

## Run the pipeline

```bash
python scripts/run_pipeline.py
```

This runs, in order: price/fundamentals fetch -> news fetch -> FinBERT sentiment
scoring -> feature engineering -> model training (with walk-forward metrics printed
to console) -> backtest (prints CAGR / Sharpe / max drawdown / hit-rate vs. Nifty 50,
and saves a chart to `reports/backtest_chart.png`).

**Important: news history accumulates over time.** Free RSS feeds only expose the
last ~24-48h of headlines, so sentiment coverage improves the more days you run the
pipeline (`data/raw/news/news_master.csv` accumulates). For a stronger demo, run it
daily for 2-3 weeks before training, or schedule it with cron / GitHub Actions.

## Launch the dashboard

```bash
streamlit run app.py
```

Shows: today's top-N picks with sentiment/technical drivers, the backtest chart vs.
Nifty 50, a per-stock drill-down (price + sentiment history), and a methodology
section with explicit limitations.

The interface uses a plain, data-journalism-style layout: a KPI band at the top
(today's top pick, walk-forward accuracy, backtest return versus the index, news
coverage), a ranked picks table with inline probability bars and plain-language
SHAP drivers per row, a benchmark comparison chart, and a per-stock drill-down.
No decorative icons or stock photography; the data and the numbers carry the
page.

## Deploying so it's live on krishgupta.in

1. Push this repo to GitHub (keep `data/`, `models/`, `reports/` out of git, they're
   already in `.gitignore`; commit a small sample/demo dataset instead if you want the
   deployed app to show something out of the box).
2. Go to [share.streamlit.io](https://share.streamlit.io) (Streamlit Community Cloud,
   free), connect your GitHub account, pick this repo, set the main file to `app.py`.
3. Streamlit Cloud gives you a URL like `your-app.streamlit.app`. Link or `<iframe>`

### Explainability

Each daily pick now comes with a **SHAP-based explanation** (`src/explain.py`),
so instead of a bare probability you get something like:

> Reliance Industries -- P(up tomorrow) = 61.2%
> Pushed up mainly by: news sentiment (+0.071), RSI (14-day momentum) (+0.044)

This uses `shap.TreeExplainer`, which computes *exact* feature attributions for
tree-based models (XGBoost) rather than an approximation -- and it's visible
directly in the Streamlit dashboard under each pick's expander.

## Daily automation (GitHub Actions)

The repo includes `.github/workflows/daily_pipeline.yml`, which runs the full
pipeline automatically **Mon-Fri at 18:00 IST** (30 min after NSE close) and commits
the refreshed outputs straight back to the repo, with no server and no manual steps.

What it does on each run:
1. Checks out the repo and installs `requirements.txt`.
2. Caches the FinBERT model weights (`~/.cache/huggingface`) between runs so it
   doesn't re-download ~400MB every single day.
3. Runs `scripts/run_pipeline.py` (fetch -> news -> sentiment -> features -> model ->
   backtest).
4. Commits the changed `data/raw/news/news_master.csv`, `data/processed/*.csv`,
   `models/*.pkl`, `models/*.csv`, and `reports/*.png` back to the repo, using
   [`git-auto-commit-action`](https://github.com/stefanzweifel/git-auto-commit-action).

Because Streamlit Community Cloud auto-redeploys on every push to the connected
branch, this means **your live dashboard's "today's picks" refresh themselves daily
with zero manual intervention** once this is set up.

**To enable it:**
1. Push this repo to GitHub as-is. The workflow is already included.
2. Go to the repo's **Settings -> Actions -> General -> Workflow permissions** and
   select **"Read and write permissions"** (required so the workflow can commit
   back to the repo).
3. That's it. No secrets or API keys are needed (yfinance and the RSS feeds are
   both free/keyless). You can also trigger a run manually any time from the
   **Actions** tab via "Run workflow" (`workflow_dispatch`).
4. Note the cron schedule (`30 12 * * 1-5`, UTC) runs Monday to Friday only; markets are
   closed on weekends, so there's nothing new to compute.

   (As noted above, `data/processed/`, `models/`, and `reports/` ARE tracked now so
   the daily workflow has something to update; only `data/raw/ohlcv/` stays ignored.)
4. Daily refresh is already wired up. See "Daily automation" above.

## Model performance (fill in after your first full run)

| Metric | Value |
|---|---|
| Walk-forward mean accuracy | _TBD_ |
| Walk-forward mean ROC-AUC | _TBD_ |
| Strategy CAGR (backtest) | _TBD_ |
| Nifty 50 CAGR (same period) | _TBD_ |
| Strategy Sharpe | _TBD_ |
| Days strategy beat index | _TBD_ |

> Being transparent about modest numbers (e.g. "beats the index on 53% of days,
> Sharpe of 0.4 vs. the index's 0.3") is far more credible to a reviewer than
> an unbelievable backtest. If results look too good, suspect leakage first.

## Possible extensions

- Swap XGBoost for an LSTM/Temporal Fusion Transformer and compare.
- Add options-market signals (India VIX, put-call ratio) as features.
- Expand from Nifty 50 to Nifty 200 for broader coverage.
- Add per-stock SHAP explanations ("why this stock ranked #1 today").
- Deploy the daily pipeline as a scheduled job (GitHub Actions / Airflow) instead of
  running manually.

## Disclaimer

This project is for educational and portfolio purposes only. It does not constitute
financial advice. Past backtested performance does not guarantee future results.

## Author

**Krish Gupta**, BS in Data Science and Applications, IIT Madras
[krishgupta.in](https://krishgupta.in) · [LinkedIn](https://www.linkedin.com/in/krish-gupta-11612327a)
