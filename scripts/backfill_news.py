"""Backfill historical news via configured Alpha Vantage adapter.

Usage:
  set ALPHAVANTAGE_API_KEY=...
  py scripts/backfill_news.py --from 20250101T0000 --to 20261201T2359 --tickers RELIANCE.NS,TCS.NS

Alpha Vantage symbols may use provider-specific ticker conventions. Validate
mapping against provider documentation/account before running.
"""
import argparse, os, sys
sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.historical_news import AlphaVantageNewsSentiment, append_archive

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--from",dest="time_from",required=True)
    p.add_argument("--to",dest="time_to",required=True)
    p.add_argument("--tickers",default="")
    p.add_argument("--limit",type=int,default=1000)
    p.add_argument("--output",default="data/raw/news/historical_news_archive.parquet")
    a=p.parse_args()
    api=os.environ.get("ALPHAVANTAGE_API_KEY")
    provider=AlphaVantageNewsSentiment(api)
    tickers=[x.strip() for x in a.tickers.split(",") if x.strip()] or None
    records=provider.fetch(tickers,a.time_from,a.time_to,a.limit)
    added=append_archive(records,a.output)
    print(f"Fetched {len(records)} provider records; archive now has {added} unique rows at {a.output}")
if __name__=="__main__": main()
