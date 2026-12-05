"""
src/sentiment.py
Scores each news headline with FinBERT (a BERT model fine-tuned on
financial text: https://huggingface.co/ProsusAI/finbert) and aggregates to
one sentiment score per (date, ticker).

Run standalone:
    python -m src.sentiment
"""
import os
import sys
import pandas as pd
from transformers import pipeline

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import DATA_RAW_NEWS, DATA_PROCESSED

_FINBERT_MODEL = "ProsusAI/finbert"
_LABEL_TO_SCORE = {"positive": 1.0, "neutral": 0.0, "negative": -1.0}


def load_finbert():
    """Lazily load the FinBERT sentiment pipeline. Downloads the model
    (~400MB) on first run; cached by `transformers` afterwards."""
    return pipeline("sentiment-analysis", model=_FINBERT_MODEL, tokenizer=_FINBERT_MODEL)


def score_headlines(df, text_col="headline", batch_size=16):
    """Adds `sentiment_label` and `sentiment_score` (-1..+1, weighted by
    model confidence) columns to df."""
    if df.empty:
        df["sentiment_label"] = []
        df["sentiment_score"] = []
        return df

    clf = load_finbert()
    texts = df[text_col].fillna("").tolist()
    results = clf(texts, batch_size=batch_size, truncation=True)

    labels = [r["label"].lower() for r in results]
    scores = [
        _LABEL_TO_SCORE.get(r["label"].lower(), 0.0) * r["score"]
        for r in results
    ]
    df = df.copy()
    df["sentiment_label"] = labels
    df["sentiment_score"] = scores
    return df


def aggregate_daily_sentiment(df):
    """Collapse per-headline scores to one row per (date, ticker):
    mean sentiment score + number of headlines (a confidence/volume signal)."""
    if df.empty:
        return pd.DataFrame(columns=["date", "ticker", "sentiment_score", "news_count"])
    agg = (
        df.groupby(["date", "ticker"])
        .agg(sentiment_score=("sentiment_score", "mean"), news_count=("headline", "count"))
        .reset_index()
    )
    return agg


def main():
    master_path = os.path.join(DATA_RAW_NEWS, "news_master.csv")
    if not os.path.exists(master_path):
        raise FileNotFoundError(
            f"{master_path} not found. Run `python -m src.news_fetch` first."
        )
    news = pd.read_csv(master_path)
    print(f"Scoring {len(news)} headlines with FinBERT...")
    scored = score_headlines(news)

    os.makedirs(DATA_PROCESSED, exist_ok=True)
    scored.to_csv(os.path.join(DATA_PROCESSED, "news_scored.csv"), index=False)

    daily = aggregate_daily_sentiment(scored)
    daily.to_csv(os.path.join(DATA_PROCESSED, "sentiment_daily.csv"), index=False)
    print(f"Saved per-headline scores and daily aggregates under {DATA_PROCESSED}/")


if __name__ == "__main__":
    main()
