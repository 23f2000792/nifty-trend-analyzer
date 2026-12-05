# Production hardening and dashboard upgrade

## Changes in this release
- Fixed malformed production feature-list declaration that caused import-time `NameError`.
- Made classifier and SHAP explanation paths accept the serialized `{model, features}` bundle, which is what the training routine writes.
- Removed duplicate ticker-session rows and invalid target values before training; added schema and target-class checks.
- Defaulted the deployed sentiment backend to lightweight VADER and removed optional Torch/Transformers from base install requirements. FinBERT remains opt-in through `requirements-finbert.txt`.
- Added a Market Pulse tab with market breadth, latest session movement, sentiment distribution, field coverage, constituent snapshot, stale-data warning and CSV export.
- Expanded Performance Lab with drawdown, rolling Sharpe, return distribution, fold metrics and downloads.
- Corrected news coverage KPIs to count names with news rather than sum log-transformed `news_count`.
- Refined production UI layout, chart interactions and contextual warnings.

## Deployment notes
- Runtime is pinned to Python 3.11 in `runtime.txt`.
- Base deployment intentionally avoids FinBERT's heavyweight model/dependencies. To opt in, install `requirements-finbert.txt` and set `SENTIMENT_BACKEND=finbert`.
- Do not store API keys in source or commit `.env`; use Streamlit Secrets or deployment environment variables.
- A Streamlit page-visit-triggered refresh is not a durable scheduler. For a production service, schedule fetch/train jobs separately, persist versioned outputs and model artifacts in durable object storage, and let the app read the last successful artifact manifest. Add locking to prevent concurrent jobs, monitoring/alerts, provider retry/backoff and data lineage.
- `yfinance` and RSS sources are best-effort community data sources, not exchange-certified feeds or service-level agreements.
- The current dashboard remains an educational research tool, not an execution system or investment recommendation.

## Validation performed
- Python bytecode compilation across all project `.py` files.
- Static review of model serialization/consumption paths.
- No live market provider call, full training run, Streamlit browser test, or cloud deployment test was possible in this environment. Validate on Streamlit Cloud after deployment and inspect logs.
