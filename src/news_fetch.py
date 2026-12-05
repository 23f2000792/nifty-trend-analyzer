"""
src/news_fetch.py
Pulls financial news headlines from free RSS feeds (no API key needed) and
tags each headline with the Nifty 50 ticker(s) it mentions, via simple
keyword/alias matching.

Run standalone:
    python -m src.news_fetch
"""
import os
import sys
import datetime as dt
import pandas as pd
import feedparser

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import RSS_FEEDS, COMPANY_ALIASES, DATA_RAW_NEWS


def fetch_raw_headlines(feeds=RSS_FEEDS):
    """Pull entries from each RSS feed. Returns a list of dicts:
    {title, summary, link, published, source}."""
    rows = []
    for url in feeds:
        try:
            feed = feedparser.parse(url)
            source = feed.feed.get("title", url)
            for entry in feed.entries:
                rows.append({
                    "title": entry.get("title", ""),
                    "summary": entry.get("summary", entry.get("description", "")),
                    "link": entry.get("link", ""),
                    "published": entry.get("published", ""),
                    "source": source,
                })
        except Exception as e:
            print(f"  [error] feed {url}: {e}")
    return rows


def match_tickers(text, aliases=COMPANY_ALIASES):
    """Return the list of tickers whose aliases appear (case-insensitive,
    substring match) inside `text`."""
    text_lower = text.lower()
    matched = []
    for ticker, names in aliases.items():
        for name in names:
            if name.lower() in text_lower:
                matched.append(ticker)
                break
    return matched


def build_news_dataframe(rows):
    """Explode each headline into one row per matched ticker. Headlines
    matching no tracked company are dropped (not useful for per-stock
    sentiment)."""
    records = []
    for row in rows:
        full_text = f"{row['title']} {row.get('summary', '')}"
        tickers = match_tickers(full_text)
        for ticker in tickers:
            records.append({
                "date": dt.date.today().isoformat(),
                "ticker": ticker,
                "headline": row["title"],
                "summary": row.get("summary", ""),
                "link": row["link"],
                "source": row["source"],
            })
    return pd.DataFrame(records)


def main():
    rows = fetch_raw_headlines()
    print(f"Pulled {len(rows)} raw headlines from {len(RSS_FEEDS)} feeds")
    df = build_news_dataframe(rows)
    print(f"{len(df)} headlines matched to tracked companies")

    os.makedirs(DATA_RAW_NEWS, exist_ok=True)
    out_path = os.path.join(DATA_RAW_NEWS, f"news_{dt.date.today().isoformat()}.csv")
    df.to_csv(out_path, index=False)
    print(f"Saved -> {out_path}")

    # Append to a running master file too, so sentiment history accumulates
    # across days (RSS feeds only show the last ~24-48h of news).
    master_path = os.path.join(DATA_RAW_NEWS, "news_master.csv")
    if os.path.exists(master_path):
        master = pd.read_csv(master_path)
        combined = pd.concat([master, df], ignore_index=True)
        combined = combined.drop_duplicates(subset=["date", "ticker", "headline"])
    else:
        combined = df
    combined.to_csv(master_path, index=False)
    print(f"Master news file updated -> {master_path} ({len(combined)} total rows)")


if __name__ == "__main__":
    main()
