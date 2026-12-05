"""
src/backtest.py
Walk-forward backtest: on each test day, take the model's top-N predicted
stocks, simulate an equal-weight next-day return, and compare the resulting
cumulative return curve against the Nifty 50 index itself (^NSEI). This is
the step that actually tells you whether the signal has any edge -- a
model with great classification accuracy can still lose to a buy-and-hold
benchmark, so always report both.

Run standalone:
    python -m src.backtest
"""
import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import DATA_PROCESSED, DATA_RAW_OHLCV, REPORTS_DIR, BENCHMARK_TICKER, TOP_N_PICKS
from src.features import FEATURE_COLUMNS
from src.model import walk_forward_splits, clean_numeric_features
from xgboost import XGBClassifier


def load_benchmark_returns():
    path = os.path.join(DATA_RAW_OHLCV, f"{BENCHMARK_TICKER.replace('^', '').replace('.', '_')}.csv")
    if not os.path.exists(path):
        # yfinance keeps the caret in the filename after our replace() calls above
        alt = os.path.join(DATA_RAW_OHLCV, f"{BENCHMARK_TICKER.replace('.', '_')}.csv")
        path = alt
    df = pd.read_csv(path, parse_dates=["Date"])
    df = df.sort_values("Date")
    df["bench_return"] = df["Close"].pct_change().shift(-1)  # next-day return, aligned like our target
    return df[["Date", "bench_return"]]


def run_backtest(df, top_n=TOP_N_PICKS):
    df = df.copy()
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.replace([np.inf, -np.inf], np.nan)
    if "next_day_return" in df.columns:
        df = df.dropna(subset=["next_day_return"])
    df = df.dropna(subset=["target_up", "Date"]).sort_values("Date").reset_index(drop=True)

    daily_results = []
    for fold, (train_idx, test_idx) in enumerate(walk_forward_splits(df)):
        X_train = clean_numeric_features(df.loc[train_idx, FEATURE_COLUMNS])
        y_train = df.loc[train_idx, "target_up"].astype(int)
        usable = X_train.columns[X_train.notna().any(axis=0)]
        X_train = X_train[usable]
        if len(usable) == 0:
            continue
        model = XGBClassifier(
            n_estimators=200, max_depth=4, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, eval_metric="logloss", random_state=42,
        )
        model.fit(X_train, y_train)

        test_df = df.loc[test_idx].copy()
        X_test = clean_numeric_features(test_df[usable])
        test_df["prob_up"] = model.predict_proba(X_test)[:, 1]

        for date, day_group in test_df.groupby("Date"):
            picks = day_group.sort_values("prob_up", ascending=False).head(top_n)
            strategy_return = picks["next_day_return"].mean()
            daily_results.append({"Date": date, "strategy_return": strategy_return, "fold": fold})

    results = pd.DataFrame(daily_results)
    if results.empty:
        raise ValueError("Backtest produced no folds. Check feature coverage and history length.")
    results = results.drop_duplicates(subset="Date").sort_values("Date")

    bench = load_benchmark_returns()
    results = results.merge(bench, on="Date", how="left")
    results["bench_return"] = results["bench_return"].fillna(0)
    results["strategy_return"] = results["strategy_return"].fillna(0)

    results["strategy_cum"] = (1 + results["strategy_return"]).cumprod()
    results["bench_cum"] = (1 + results["bench_return"]).cumprod()
    return results


def compute_metrics(results):
    strat = results["strategy_return"]
    bench = results["bench_return"]
    trading_days_per_year = 252

    def cagr(returns):
        total_return = (1 + returns).prod()
        years = len(returns) / trading_days_per_year
        return total_return ** (1 / years) - 1 if years > 0 else np.nan

    def sharpe(returns):
        if returns.std() == 0:
            return np.nan
        return (returns.mean() / returns.std()) * np.sqrt(trading_days_per_year)

    def max_drawdown(cum_returns):
        running_max = cum_returns.cummax()
        drawdown = (cum_returns - running_max) / running_max
        return drawdown.min()

    metrics = {
        "strategy_CAGR": cagr(strat),
        "benchmark_CAGR": cagr(bench),
        "strategy_sharpe": sharpe(strat),
        "benchmark_sharpe": sharpe(bench),
        "strategy_max_drawdown": max_drawdown(results["strategy_cum"]),
        "benchmark_max_drawdown": max_drawdown(results["bench_cum"]),
        "hit_rate_vs_benchmark": (strat > bench).mean(),
    }
    return metrics


def plot_backtest(results, out_path=os.path.join(REPORTS_DIR, "backtest_chart.png")):
    os.makedirs(REPORTS_DIR, exist_ok=True)
    plt.figure(figsize=(10, 5))
    plt.plot(results["Date"], results["strategy_cum"], label="Strategy (Top-N picks)")
    plt.plot(results["Date"], results["bench_cum"], label="Nifty 50 Index", linestyle="--")
    plt.title("Strategy vs Nifty 50 -- Cumulative Return")
    plt.xlabel("Date")
    plt.ylabel("Cumulative growth of 1 unit")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    print(f"Backtest chart saved -> {out_path}")


def main():
    feat_path = os.path.join(DATA_PROCESSED, "features.csv")
    df = pd.read_csv(feat_path)
    results = run_backtest(df)

    os.makedirs(DATA_PROCESSED, exist_ok=True)
    results.to_csv(os.path.join(DATA_PROCESSED, "backtest_results.csv"), index=False)

    metrics = compute_metrics(results)
    print("\nBacktest metrics:")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")

    plot_backtest(results)


if __name__ == "__main__":
    main()
