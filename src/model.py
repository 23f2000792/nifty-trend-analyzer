"""
src/model.py
Trains a binary classifier (XGBoost) to predict whether a stock closes up
the following trading day, using a walk-forward (time-respecting) split so
we never leak future information into training -- critical for an honest
market-prediction project.

Run standalone:
    python -m src.model
"""
import os
import sys
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from xgboost import XGBClassifier

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import DATA_PROCESSED, MODELS_DIR, RANDOM_STATE
from src.features import FEATURE_COLUMNS


def walk_forward_splits(df, date_col="Date", n_splits=5, test_size_days=40):
    """Yields (train_idx, test_idx) index arrays using an expanding window
    over *sorted unique dates* -- avoids any lookahead bias. Each fold's
    test window is test_size_days long and immediately follows training."""
    dates = sorted(df[date_col].unique())
    n = len(dates)
    fold_size = test_size_days
    for i in range(n_splits):
        test_end = n - (n_splits - 1 - i) * fold_size
        test_start = test_end - fold_size
        train_end = test_start
        if train_end <= 0 or test_start < 0 or test_end > n:
            continue
        train_dates = set(dates[:train_end])
        test_dates = set(dates[test_start:test_end])
        train_idx = df.index[df[date_col].isin(train_dates)]
        test_idx = df.index[df[date_col].isin(test_dates)]
        if len(train_idx) == 0 or len(test_idx) == 0:
            continue
        yield train_idx, test_idx


def clean_numeric_features(X):
    """Normalize feature dtypes and remove infinities/extreme overflow values."""
    X = X.copy()
    for col in X.columns:
        X[col] = pd.to_numeric(X[col], errors="coerce")
    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.mask(X.abs() > 1e12, np.nan)
    return X


def train_and_evaluate(df, feature_cols=FEATURE_COLUMNS, target_col="target_up"):
    df = df.copy()
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.replace([np.inf, -np.inf], np.nan)
    # Do not train on the final row for each ticker: next-day return is unknown.
    if "next_day_return" in df.columns:
        df = df.dropna(subset=["next_day_return"])
    df = df.dropna(subset=[target_col, "Date"]).sort_values("Date").reset_index(drop=True)

    fold_metrics = []
    last_model = None
    for fold, (train_idx, test_idx) in enumerate(walk_forward_splits(df)):
        X_train = clean_numeric_features(df.loc[train_idx, feature_cols])
        X_test = clean_numeric_features(df.loc[test_idx, feature_cols])
        y_train = df.loc[train_idx, target_col].astype(int)
        y_test = df.loc[test_idx, target_col].astype(int)
        # Remove columns that have no usable observations in this training fold.
        usable = X_train.columns[X_train.notna().any(axis=0)]
        X_train, X_test = X_train[usable], X_test[usable]
        if len(usable) == 0:
            continue

        model = XGBClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
        )
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        proba = model.predict_proba(X_test)[:, 1]

        metrics = {
            "fold": fold,
            "accuracy": accuracy_score(y_test, preds),
            "precision": precision_score(y_test, preds, zero_division=0),
            "recall": recall_score(y_test, preds, zero_division=0),
            "f1": f1_score(y_test, preds, zero_division=0),
            "roc_auc": roc_auc_score(y_test, proba) if y_test.nunique() > 1 else np.nan,
            "n_train": len(train_idx),
            "n_test": len(test_idx),
        }
        fold_metrics.append(metrics)
        last_model = model
        print(f"Fold {fold}: acc={metrics['accuracy']:.3f}  auc={metrics['roc_auc']:.3f}  "
              f"n_train={metrics['n_train']}  n_test={metrics['n_test']}")

    metrics_df = pd.DataFrame(fold_metrics)
    print("\nMean across folds:")
    print(metrics_df[["accuracy", "precision", "recall", "f1", "roc_auc"]].mean())

    # Refit a final model on ALL data for live daily predictions.
    final_model = XGBClassifier(
        n_estimators=200, max_depth=4, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, eval_metric="logloss",
        random_state=RANDOM_STATE,
    )
    X_all = clean_numeric_features(df[feature_cols])
    y_all = df[target_col].astype(int)
    usable = X_all.columns[X_all.notna().any(axis=0)]
    X_all = X_all[usable]
    if X_all.empty:
        raise ValueError("No usable numeric features remain after cleaning.")
    final_model.fit(X_all, y_all)

    return final_model, metrics_df


def predict_latest(model, df, feature_cols=FEATURE_COLUMNS, top_n=5):
    """Takes the most recent row per ticker and ranks by P(up tomorrow)."""
    df = df.copy()
    df["Date"] = pd.to_datetime(df["Date"])
    latest = df.sort_values("Date").groupby("ticker").tail(1)
    model_cols = list(getattr(model, "feature_names_in_", feature_cols))
    X_latest = clean_numeric_features(latest[model_cols])
    latest["prob_up"] = model.predict_proba(X_latest)[:, 1]
    ranked = latest.sort_values("prob_up", ascending=False)
    return ranked[["ticker", "Date", "prob_up", "rsi_14", "macd_diff",
                   "sentiment_score", "news_count"]].head(top_n)


def main():
    feat_path = os.path.join(DATA_PROCESSED, "features.csv")
    if not os.path.exists(feat_path):
        raise FileNotFoundError(f"{feat_path} not found. Run `python -m src.features` first.")
    df = pd.read_csv(feat_path)

    model, metrics_df = train_and_evaluate(df)

    os.makedirs(MODELS_DIR, exist_ok=True)
    joblib.dump(model, os.path.join(MODELS_DIR, "xgb_model.pkl"))
    metrics_df.to_csv(os.path.join(MODELS_DIR, "walk_forward_metrics.csv"), index=False)
    print(f"\nModel saved -> {MODELS_DIR}/xgb_model.pkl")

    top_picks = predict_latest(model, df)
    print("\nToday's top picks:")
    print(top_picks)


if __name__ == "__main__":
    main()
