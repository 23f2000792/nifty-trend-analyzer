"""
src/explain.py
Explainability layer for the trend model: computes per-prediction SHAP
values so the dashboard can show *why* a stock ranked highly today
(e.g. "driven mostly by positive news sentiment and RSI momentum"), not
just a bare probability.

Uses TreeExplainer, which is exact (not approximated) for tree-based
models like XGBoost and fast enough to run on-the-fly for a handful of
rows (the daily top-N picks) rather than the whole dataset.

Run standalone (prints a text explanation for today's top picks):
    python -m src.explain
"""
import os
import sys
import joblib
import numpy as np
import pandas as pd
import shap

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import NIFTY50, MODELS_DIR, DATA_PROCESSED, TOP_N_PICKS
from src.features import FEATURE_COLUMNS
from src.model import predict_latest, clean_numeric_features

# Friendly display names for each feature, used in generated explanations.
FEATURE_LABELS = {
    "rsi_14": "RSI (14-day momentum)",
    "macd": "MACD",
    "macd_signal": "MACD signal line",
    "macd_diff": "MACD momentum",
    "price_to_sma20": "price vs. 20-day average",
    "price_to_ema20": "price vs. 20-day EMA",
    "volatility_10d": "10-day volatility",
    "volume_change_pct": "volume change",
    "trailing_pe": "P/E ratio",
    "sector": "sector",
    "sentiment_score": "news sentiment",
    "news_count": "news coverage volume",
    "has_news": "news presence",
}


def load_explainer(model):
    """TreeExplainer is exact for tree ensembles (XGBoost/LightGBM/RandomForest)
    and much faster than KernelExplainer -- no background sampling needed."""
    return shap.TreeExplainer(model)


def explain_predictions(model, df, feature_cols=FEATURE_COLUMNS, top_n=TOP_N_PICKS):
    """Returns (picks_df, shap_values) for the latest row per ticker, ranked
    by predicted P(up). shap_values aligns row-for-row with picks_df."""
    df = df.copy()
    df["Date"] = pd.to_datetime(df["Date"])
    latest = df.sort_values("Date").groupby("ticker").tail(1)
    if isinstance(model, dict):
        estimator = model["model"]
        model_cols = list(model.get("features", feature_cols))
    else:
        estimator = model
        model_cols = list(getattr(model, "feature_names_in_", feature_cols))
    model_cols = [c for c in model_cols if c in latest.columns]
    if not model_cols:
        raise ValueError("No trained model features are available in the latest feature table.")
    latest_X = clean_numeric_features(latest[model_cols])
    latest["prob_up"] = estimator.predict_proba(latest_X)[:, 1]
    picks = latest.sort_values("prob_up", ascending=False).head(top_n).reset_index(drop=True)

    explainer = load_explainer(estimator)
    shap_values = explainer.shap_values(clean_numeric_features(picks[model_cols]))
    # XGBClassifier binary case: shap_values is already a single (n, n_features)
    # array for the positive class with TreeExplainer in recent shap versions.
    if isinstance(shap_values, list):
        shap_values = shap_values[1]  # class-1 ("up") contributions

    return picks, shap_values


def top_drivers_text(picks, shap_values, feature_cols=FEATURE_COLUMNS, n_drivers=2):
    """For each row, returns a short human-readable string naming the
    top `n_drivers` features pushing the prediction up or down, e.g.
    'driven up by: news sentiment (+0.08), RSI momentum (+0.05)'."""
    explanations = []
    for i in range(len(picks)):
        row_shap = shap_values[i]
        order = np.argsort(-np.abs(row_shap))[:n_drivers]
        parts = []
        for idx in order:
            fname = feature_cols[idx]
            label = FEATURE_LABELS.get(fname, fname)
            val = row_shap[idx]
            sign = "+" if val >= 0 else "-"
            parts.append(f"{label} ({sign}{abs(val):.3f})")
        direction = "up" if row_shap.sum() >= 0 else "down"
        explanations.append(f"Pushed {direction} mainly by: " + ", ".join(parts))
    return explanations


def main():
    feat_path = os.path.join(DATA_PROCESSED, "features.csv")
    model_path = os.path.join(MODELS_DIR, "xgb_model.pkl")
    if not os.path.exists(feat_path) or not os.path.exists(model_path):
        raise FileNotFoundError(
            "Run the pipeline first (`python scripts/run_pipeline.py`) before explaining predictions."
        )

    df = pd.read_csv(feat_path)
    model = joblib.load(model_path)

    picks, shap_values = explain_predictions(model, df)
    reasons = top_drivers_text(picks, shap_values)

    print("Today's top picks with explanations:\n")
    for i, row in picks.iterrows():
        company = NIFTY50.get(row["ticker"], row["ticker"])
        print(f"{company} ({row['ticker']}) -- P(up tomorrow) = {row['prob_up']*100:.1f}%")
        print(f"  {reasons[i]}\n")


if __name__ == "__main__":
    main()
