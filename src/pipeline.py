"""
src/pipeline.py
Runs every pipeline stage as plain function calls, so the same sequence
works from the command line (scripts/run_pipeline.py) and from inside the
running Streamlit app itself. app.py wraps run_full_pipeline() in a
Streamlit cache with a time-to-live, so the dashboard refreshes itself on
a timer with no manual step, no local terminal, and no GitHub Actions
dependency.
"""
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import data_fetch, news_fetch, sentiment, features, model, backtest


def run_full_pipeline():
    """Fetches fresh data, scores sentiment, builds features, trains the
    model and runs the backtest, writing every stage's output to disk the
    same way the standalone scripts do. Returns nothing; app.py reloads
    the written CSV/model files afterwards so there is one source of
    truth for both the CLI and the live app."""
    data_fetch.main()
    news_fetch.main()
    sentiment.main()
    features.build_feature_table()
    model.main()
    backtest.main()


if __name__ == "__main__":
    run_full_pipeline()
