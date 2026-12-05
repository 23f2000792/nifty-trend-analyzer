"""
src/sentiment.py
Scores each news headline for sentiment and aggregates to one score per
(date, ticker). Supports two backends, chosen by config.SENTIMENT_BACKEND:

  "vader"   (default) - lightweight, pure-Python lexicon scorer. No model
            download, tiny memory footprint, runs in milliseconds. This is
            what the live Streamlit app uses, since Streamlit Community
            Cloud's free tier has a tight memory budget and the app may
            score headlines on every cold start.

  "finbert" - ProsusAI/finbert, a BERT model fine-tuned on financial text
            (https://huggingface.co/ProsusAI/finbert). More accurate on
            financial language, but needs torch + transformers and about
            400MB of weights. Better suited to a local run or a GitHub
            Actions job than a memory-capped web container.

Run standalone:
    python -m src.sentiment
    SENTIMENT_BACKEND=finbert python -m src.sentiment
"""
import os
import sys
import pandas as pd

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import DATA_RAW_NEWS, DATA_PROCESSED, SENTIMENT_BACKEND

_FINBERT_MODEL = "ProsusAI/finbert"
_FINBERT_LABEL_TO_SCORE = {"positive": 1.0, "neutral": 0.0, "negative": -1.0}

_vader_analyzer = None
_finbert_pipeline = None


def _get_vader():
    global _vader_analyzer
    if _vader_analyzer is None:
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
        _vader_analyzer = SentimentIntensityAnalyzer()
    return _vader_analyzer


def _get_finbert():
    """Lazily import torch/transformers so the vader path never pays for
    them. Downloads the model (~400MB) on first run; cached afterwards."""
    global _finbert_pipeline
    if _finbert_pipeline is None:
        from transformers import pipeline
        _finbert_pipeline = pipeline("sentiment-analysis", model=_FINBERT_MODEL, tokenizer=_FINBERT_MODEL)
    return _finbert_pipeline


def score_headlines_vader(df, text_col="headline"):
    analyzer = _get_vader()
    texts = df[text_col].fillna("").tolist()
    scores = [analyzer.polarity_scores(t)["compound"] for t in texts]
    labels = ["positive" if s > 0.1 else "negative" if s < -0.1 else "neutral" for s in scores]
    df = df.copy()
    df["sentiment_label"] = labels
    df["sentiment_score"] = scores
    return df


def score_headlines_finbert(df, text_col="headline", batch_size=16):
    clf = _get_finbert()
    texts = df[text_col].fillna("").tolist()
    results = clf(texts, batch_size=batch_size, truncation=True)
    labels = [r["label"].lower() for r in results]
    scores = [_FINBERT_LABEL_TO_SCORE.get(r["label"].lower(), 0.0) * r["score"] for r in results]
    df = df.copy()
    df["sentiment_label"] = labels
    df["sentiment_score"] = scores
    return df


def score_headlines(df, text_col="headline", backend=None):
    """Adds `sentiment_label` and `sentiment_score` (-1..+1) columns to df,
    using the backend named by `backend`, or config.SENTIMENT_BACKEND when
    not given."""
    backend = (backend or SENTIMENT_BACKEND).lower()
    if df.empty:
        df = df.copy()
        df["sentiment_label"] = []
        df["sentiment_score"] = []
        return df

    if backend == "finbert":
        return score_headlines_finbert(df, text_col=text_col)
    if backend == "vader":
        return score_headlines_vader(df, text_col=text_col)
    raise ValueError(f"Unknown SENTIMENT_BACKEND '{backend}', expected 'vader' or 'finbert'")


def aggregate_daily_sentiment(df):
    """Collapse per-headline scores to one row per (date, ticker): mean
    sentiment score plus number of headlines (a confidence/volume signal)."""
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
    print(f"Scoring {len(news)} headlines with the '{SENTIMENT_BACKEND}' backend...")
    scored = score_headlines(news)

    os.makedirs(DATA_PROCESSED, exist_ok=True)
    scored.to_csv(os.path.join(DATA_PROCESSED, "news_scored.csv"), index=False)

    daily = aggregate_daily_sentiment(scored)
    daily.to_csv(os.path.join(DATA_PROCESSED, "sentiment_daily.csv"), index=False)
    print(f"Saved per-headline scores and daily aggregates under {DATA_PROCESSED}/")


if __name__ == "__main__":
    main()
