"""
scripts/run_pipeline.py
Runs the full pipeline end-to-end, in order:
  1. fetch price data + fundamentals
  2. fetch news headlines
  3. score sentiment with FinBERT
  4. build the feature table
  5. train the model
  6. run the backtest

Run from the project root:
    python scripts/run_pipeline.py
"""
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import data_fetch, news_fetch, sentiment, features, model, backtest


def main():
    print("=" * 60)
    print("STEP 1/6: Fetching price data + fundamentals")
    print("=" * 60)
    data_fetch.main()

    print("\n" + "=" * 60)
    print("STEP 2/6: Fetching news headlines")
    print("=" * 60)
    news_fetch.main()

    print("\n" + "=" * 60)
    print("STEP 3/6: Scoring sentiment with FinBERT")
    print("=" * 60)
    sentiment.main()

    print("\n" + "=" * 60)
    print("STEP 4/6: Building feature table")
    print("=" * 60)
    features.build_feature_table()

    print("\n" + "=" * 60)
    print("STEP 5/6: Training model")
    print("=" * 60)
    model.main()

    print("\n" + "=" * 60)
    print("STEP 6/6: Running backtest")
    print("=" * 60)
    backtest.main()

    print("\nAll done! Run `streamlit run app.py` to view the dashboard.")


if __name__ == "__main__":
    main()
