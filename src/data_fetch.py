"""
src/data_fetch.py
Pulls daily OHLCV price history and basic fundamentals for the Nifty 50
universe (+ the benchmark index) using yfinance, and writes them to disk.

Run standalone:
    python -m src.data_fetch
"""
import os
import sys
import time
import pandas as pd
import yfinance as yf
from tqdm import tqdm

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import NIFTY50, BENCHMARK_TICKER, DATA_RAW_OHLCV, LOOKBACK_DAYS


def fetch_ohlcv(tickers, period_days=LOOKBACK_DAYS, out_dir=DATA_RAW_OHLCV, sleep_s=0.3):
    """Download daily OHLCV for each ticker and save as CSV. Returns a dict
    of {ticker: DataFrame}. Skips (with a warning) any ticker that fails."""
    os.makedirs(out_dir, exist_ok=True)
    period = f"{period_days}d"
    results = {}
    for ticker in tqdm(tickers, desc="Fetching OHLCV"):
        try:
            df = yf.Ticker(ticker).history(period=period, interval="1d", auto_adjust=True)
            if df.empty:
                print(f"  [warn] no data returned for {ticker}")
                continue
            df.index.name = "Date"
            df.to_csv(os.path.join(out_dir, f"{ticker.replace('.', '_')}.csv"))
            results[ticker] = df
        except Exception as e:
            print(f"  [error] {ticker}: {e}")
        time.sleep(sleep_s)  # be polite to Yahoo's endpoint
    return results


def fetch_fundamentals(tickers, out_path=f"{DATA_RAW_OHLCV}/../fundamentals.csv"):
    """Pull a handful of slow-moving fundamental fields per ticker
    (trailing PE, sector, market cap) via yfinance's `.info`."""
    rows = []
    for ticker in tqdm(tickers, desc="Fetching fundamentals"):
        try:
            info = yf.Ticker(ticker).info
            rows.append({
                "ticker": ticker,
                "sector": info.get("sector", "Unknown"),
                "industry": info.get("industry", "Unknown"),
                "trailing_pe": info.get("trailingPE"),
                "market_cap": info.get("marketCap"),
                "beta": info.get("beta"),
            })
        except Exception as e:
            print(f"  [error] fundamentals {ticker}: {e}")
        time.sleep(0.3)
    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    df.to_csv(out_path, index=False)
    return df


def main():
    tickers = list(NIFTY50.keys()) + [BENCHMARK_TICKER]
    fetch_ohlcv(tickers)
    fetch_fundamentals(list(NIFTY50.keys()))
    print("Done. Raw OHLCV + fundamentals saved under data/raw/.")


if __name__ == "__main__":
    main()
