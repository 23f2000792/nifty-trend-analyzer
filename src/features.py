"""
src/features.py
Builds the model-ready feature table: technical indicators (from price
history) + fundamentals + news sentiment, one row per (ticker, date),
with a next-day up/down target label.

Run standalone:
    python -m src.features
"""
import os
import sys
import pandas as pd
import numpy as np
import ta  # technical analysis library

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import NIFTY50, DATA_RAW_OHLCV, DATA_PROCESSED


def _load_ohlcv(ticker, raw_dir=DATA_RAW_OHLCV):
    path = os.path.join(raw_dir, f"{ticker.replace('.', '_')}.csv")
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path, parse_dates=["Date"])
    df = df.sort_values("Date").reset_index(drop=True)
    return df


def add_technical_indicators(df):
    """Adds RSI, MACD, SMA/EMA ratios, and volume-change features to an
    OHLCV dataframe. Expects columns: Open, High, Low, Close, Volume."""
    df = df.copy()
    df["rsi_14"] = ta.momentum.RSIIndicator(df["Close"], window=14).rsi()

    macd = ta.trend.MACD(df["Close"])
    df["macd"] = macd.macd()
    df["macd_signal"] = macd.macd_signal()
    df["macd_diff"] = macd.macd_diff()

    df["sma_20"] = df["Close"].rolling(20).mean()
    df["ema_20"] = df["Close"].ewm(span=20, adjust=False).mean()
    df["price_to_sma20"] = df["Close"] / df["sma_20"] - 1
    df["price_to_ema20"] = df["Close"] / df["ema_20"] - 1

    df["daily_return"] = df["Close"].pct_change()
    df["volatility_10d"] = df["daily_return"].rolling(10).std()
    df["volume_change_pct"] = df["Volume"].pct_change()

    # Next-day label: did the close go up the following trading day?
    df["next_day_return"] = df["Close"].shift(-1) / df["Close"] - 1
    df["target_up"] = (df["next_day_return"] > 0).astype(int)

    return df


def build_feature_table():
    fundamentals_path = os.path.join(DATA_RAW_OHLCV, "..", "fundamentals.csv")
    fundamentals = (
        pd.read_csv(fundamentals_path) if os.path.exists(fundamentals_path) else pd.DataFrame()
    )

    sentiment_path = os.path.join(DATA_PROCESSED, "sentiment_daily.csv")
    sentiment = (
        pd.read_csv(sentiment_path, parse_dates=["date"]) if os.path.exists(sentiment_path) else pd.DataFrame()
    )

    all_rows = []
    for ticker in NIFTY50:
        raw = _load_ohlcv(ticker)
        if raw is None or len(raw) < 30:
            print(f"  [skip] {ticker}: insufficient price history")
            continue
        feat = add_technical_indicators(raw)
        feat["ticker"] = ticker

        if not fundamentals.empty:
            row = fundamentals[fundamentals["ticker"] == ticker]
            feat["sector"] = row["sector"].iloc[0] if len(row) else "Unknown"
            feat["trailing_pe"] = row["trailing_pe"].iloc[0] if len(row) else np.nan
        else:
            feat["sector"] = "Unknown"
            feat["trailing_pe"] = np.nan

        # Sentiment features are keyed by India-market calendar date. Only
        # publication-dated articles should be used; the ingestion stage now
        # records feed publication time rather than assigning today's date.
        sentiment_cols = ["sentiment_score", "news_count", "sentiment_dispersion",
                          "sentiment_confidence", "positive_share", "negative_share", "neutral_share"]
        for col in sentiment_cols:
            if col not in sentiment.columns:
                sentiment[col] = 0.0
        if not sentiment.empty:
            feat["date_only"] = pd.to_datetime(feat["Date"]).dt.date.astype(str)
            tick_sent = sentiment.loc[sentiment["ticker"] == ticker, ["date"] + sentiment_cols].copy()
            tick_sent["date"] = pd.to_datetime(tick_sent["date"], errors="coerce").dt.date.astype(str)
            tick_sent = tick_sent.drop_duplicates(["date"], keep="last")
            feat = feat.merge(tick_sent, left_on="date_only", right_on="date", how="left", validate="many_to_one")
            feat.drop(columns=["date_only", "date"], inplace=True, errors="ignore")
        for col in sentiment_cols:
            feat[col] = pd.to_numeric(feat.get(col, 0.0), errors="coerce").fillna(0.0)
        feat["news_count"] = np.log1p(feat["news_count"].clip(lower=0))
        feat["has_news"] = (feat["news_count"] > 0).astype(int)
        # Smoothed sentiment persistence: avoids overreacting to one headline.
        feat = feat.sort_values("Date").reset_index(drop=True)
        feat["sentiment_3d_mean"] = feat["sentiment_score"].rolling(3, min_periods=1).mean()
        feat["sentiment_5d_mean"] = feat["sentiment_score"].rolling(5, min_periods=1).mean()
        feat["sentiment_change"] = feat["sentiment_score"].diff().fillna(0.0)

        all_rows.append(feat)

    full = pd.concat(all_rows, ignore_index=True)
    full["sector"] = full["sector"].astype("category").cat.codes
    full = full.dropna(subset=["rsi_14", "macd", "sma_20", "next_day_return"])

    os.makedirs(DATA_PROCESSED, exist_ok=True)
    out_path = os.path.join(DATA_PROCESSED, "features.csv")
    full.to_csv(out_path, index=False)
    print(f"Saved feature table -> {out_path} ({len(full)} rows, {full['ticker'].nunique()} tickers)")
    return full


FEATURE_COLUMNS = [
    "rsi_14", "macd", "macd_signal", "macd_diff",
    "price_to_sma20", "price_to_ema20",
    "volatility_10d", "volume_change_pct",
    "trailing_pe", "sector",
    "sentiment_score", "news_count", "has_news",
    "sentiment_dispersion", "sentiment_confidence",
    "positive_share", "negative_share", "neutral_share",
    "sentiment_3d_mean", "sentiment_5d_mean", "sentiment_change",
]


if __name__ == "__main__":
    build_feature_table()
