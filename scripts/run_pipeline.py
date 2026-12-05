"""
scripts/run_pipeline.py
Runs the full pipeline end to end from the command line: fetch price data
and fundamentals, fetch news, score sentiment, build features, train the
model, run the backtest.

Run from the project root:
    python scripts/run_pipeline.py

The same sequence (src/pipeline.run_full_pipeline) also runs automatically
inside the live Streamlit app on a timer, so running this script by hand
is optional, useful mainly for local development, debugging a stage, or
a scheduled CI job such as .github/workflows/daily_pipeline.yml.
"""
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.pipeline import run_full_pipeline


def main():
    print("Running the full pipeline: data fetch, news, sentiment, features, model, backtest.")
    run_full_pipeline()
    print("Done. Run `streamlit run app.py` to view the dashboard.")


if __name__ == "__main__":
    main()
