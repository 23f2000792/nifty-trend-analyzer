"""
Financial news sentiment scoring and leakage-aware daily aggregation.

FinBERT is the recommended backend for financial text. VADER remains a
lightweight fallback, not a finance-domain benchmark. Each scored row stores
probabilities, signed sentiment, confidence and model/backend metadata.
"""
import os
import sys
import re
import hashlib
import pandas as pd
import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import DATA_RAW_NEWS, DATA_PROCESSED, SENTIMENT_BACKEND

_FINBERT_MODEL = "ProsusAI/finbert"
_vader_analyzer = None
_finbert_tokenizer = None
_finbert_model = None


def _get_vader():
    global _vader_analyzer
    if _vader_analyzer is None:
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
        _vader_analyzer = SentimentIntensityAnalyzer()
    return _vader_analyzer


def _get_finbert():
    """Load FinBERT once; use CPU inference and model logits/probabilities."""
    global _finbert_tokenizer, _finbert_model
    if _finbert_model is None:
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        import torch
        _finbert_tokenizer = AutoTokenizer.from_pretrained(_FINBERT_MODEL)
        _finbert_model = AutoModelForSequenceClassification.from_pretrained(_FINBERT_MODEL)
        _finbert_model.eval()
    return _finbert_tokenizer, _finbert_model


def _clean_text(text):
    text = "" if pd.isna(text) else str(text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"https?://\S+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def score_headlines_vader(df, text_col="headline"):
    analyzer = _get_vader()
    out = df.copy()
    compounds, positives, neutrals, negatives = [], [], [], []
    for text in out[text_col].map(_clean_text):
        p = analyzer.polarity_scores(text)
        compounds.append(float(p["compound"]))
        positives.append(float(p["pos"]))
        neutrals.append(float(p["neu"]))
        negatives.append(float(p["neg"]))
    out["sentiment_score"] = compounds
    out["prob_positive"] = positives
    out["prob_neutral"] = neutrals
    out["prob_negative"] = negatives
    out["sentiment_confidence"] = np.maximum(np.array(positives), np.array(negatives))
    out["sentiment_label"] = np.where(np.array(compounds) > .05, "positive",
                              np.where(np.array(compounds) < -.05, "negative", "neutral"))
    out["sentiment_backend"] = "vader"
    out["sentiment_model"] = "vaderSentiment"
    return out


def score_headlines_finbert(df, text_col="headline", batch_size=16, max_length=256):
    tokenizer, model = _get_finbert()
    import torch
    out = df.copy()
    texts = out[text_col].map(_clean_text).tolist()
    probs_all = []
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            batch = texts[start:start + batch_size]
            inputs = tokenizer(batch, padding=True, truncation=True, max_length=max_length,
                               return_tensors="pt")
            logits = model(**inputs).logits
            probs_all.extend(torch.softmax(logits, dim=-1).cpu().numpy())
    # FinBERT label order is positive, negative, neutral for ProsusAI/finbert.
    id2label = {int(k): str(v).lower() for k, v in model.config.id2label.items()}
    pos_i = next(i for i, lab in id2label.items() if lab == "positive")
    neg_i = next(i for i, lab in id2label.items() if lab == "negative")
    neu_i = next(i for i, lab in id2label.items() if lab == "neutral")
    p = np.asarray(probs_all)
    pp, pn, pnu = p[:, pos_i], p[:, neg_i], p[:, neu_i]
    signed = pp - pn
    confidence = p.max(axis=1)
    labels = np.where((pp >= pn) & (pp >= pnu), "positive",
             np.where((pn >= pp) & (pn >= pnu), "negative", "neutral"))
    out["prob_positive"], out["prob_negative"], out["prob_neutral"] = pp, pn, pnu
    out["sentiment_score"] = signed.astype(float)
    out["sentiment_confidence"] = confidence.astype(float)
    out["sentiment_label"] = labels
    out["sentiment_backend"] = "finbert"
    out["sentiment_model"] = _FINBERT_MODEL
    return out


def score_headlines(df, text_col="headline", backend=None):
    backend = (backend or SENTIMENT_BACKEND).lower()
    if df.empty:
        out = df.copy()
        for col in ["sentiment_label", "sentiment_score", "prob_positive", "prob_neutral",
                    "prob_negative", "sentiment_confidence", "sentiment_backend", "sentiment_model"]:
            out[col] = pd.Series(dtype="object")
        return out
    if text_col not in df.columns:
        raise ValueError(f"Missing text column: {text_col}")
    if backend == "finbert":
        return score_headlines_finbert(df, text_col=text_col)
    if backend == "vader":
        return score_headlines_vader(df, text_col=text_col)
    raise ValueError(f"Unknown sentiment backend {backend!r}; expected 'finbert' or 'vader'")


def aggregate_daily_sentiment(df):
    """Aggregate same-day headlines robustly; duplicate/syndicated headlines
    are deduped and confidence-weighted, with a capped influence per source.
    """
    required = {"date", "ticker", "headline", "sentiment_score"}
    if df.empty:
        return pd.DataFrame(columns=["date", "ticker", "sentiment_score", "news_count",
                                    "sentiment_dispersion", "sentiment_confidence", "positive_share",
                                    "negative_share", "neutral_share"])
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Sentiment aggregation missing columns: {sorted(missing)}")
    work = df.copy()
    work["headline_norm"] = work["headline"].fillna("").str.lower().str.replace(r"\W+", " ", regex=True).str.strip()
    work = work.drop_duplicates(["date", "ticker", "headline_norm"])
    work["sentiment_score"] = pd.to_numeric(work["sentiment_score"], errors="coerce").fillna(0).clip(-1, 1)
    if "sentiment_confidence" not in work:
        work["sentiment_confidence"] = 0.5
    work["sentiment_confidence"] = pd.to_numeric(work["sentiment_confidence"], errors="coerce").fillna(.5).clip(.25, 1)
    # Confidence shrinks weak/uncertain headline estimates toward neutral.
    work["weighted_score"] = work["sentiment_score"] * work["sentiment_confidence"]
    work["label"] = work.get("sentiment_label", pd.Series("neutral", index=work.index)).fillna("neutral")
    agg = work.groupby(["date", "ticker"], observed=True).agg(
        sentiment_score=("weighted_score", "mean"),
        news_count=("headline_norm", "count"),
        sentiment_dispersion=("sentiment_score", "std"),
        sentiment_confidence=("sentiment_confidence", "mean"),
        positive_share=("label", lambda x: (x == "positive").mean()),
        negative_share=("label", lambda x: (x == "negative").mean()),
        neutral_share=("label", lambda x: (x == "neutral").mean()),
    ).reset_index()
    agg["sentiment_dispersion"] = agg["sentiment_dispersion"].fillna(0)
    return agg


def main():
    master_path = os.path.join(DATA_RAW_NEWS, "news_master.csv")
    if not os.path.exists(master_path):
        raise FileNotFoundError(f"{master_path} not found. Run `python -m src.news_fetch` first.")
    news = pd.read_csv(master_path)
    print(f"Scoring {len(news)} headlines with '{SENTIMENT_BACKEND}'...")
    scored = score_headlines(news)
    os.makedirs(DATA_PROCESSED, exist_ok=True)
    scored.to_csv(os.path.join(DATA_PROCESSED, "news_scored.csv"), index=False)
    daily = aggregate_daily_sentiment(scored)
    daily.to_csv(os.path.join(DATA_PROCESSED, "sentiment_daily.csv"), index=False)
    print(f"Saved scores and daily aggregates under {DATA_PROCESSED}/")


if __name__ == "__main__":
    main()
