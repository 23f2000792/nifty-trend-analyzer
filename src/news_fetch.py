"""RSS headline ingestion with publication-time normalization and robust ticker tagging."""
import os, sys, datetime as dt, re
from email.utils import parsedate_to_datetime
import pandas as pd
import feedparser

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import RSS_FEEDS, COMPANY_ALIASES, DATA_RAW_NEWS


def _published_date(entry):
    """Use feed publication timestamp; convert to India market timezone."""
    try:
        if entry.get("published_parsed"):
            stamp = dt.datetime(*entry.published_parsed[:6], tzinfo=dt.timezone.utc)
        elif entry.get("updated_parsed"):
            stamp = dt.datetime(*entry.updated_parsed[:6], tzinfo=dt.timezone.utc)
        elif entry.get("published"):
            stamp = parsedate_to_datetime(entry.published)
        else:
            return dt.datetime.now(dt.timezone.utc).astimezone(dt.timezone(dt.timedelta(hours=5, minutes=30))).date().isoformat()
        if stamp.tzinfo is None: stamp = stamp.replace(tzinfo=dt.timezone.utc)
        india = stamp.astimezone(dt.timezone(dt.timedelta(hours=5, minutes=30)))
        return india.date().isoformat()
    except Exception:
        return dt.datetime.now(dt.timezone(dt.timedelta(hours=5, minutes=30))).date().isoformat()


def fetch_raw_headlines(feeds=RSS_FEEDS):
    rows=[]
    for url in feeds:
        try:
            feed=feedparser.parse(url)
            source=feed.feed.get("title",url)
            if getattr(feed,"bozo",False):
                print(f"  [warn] malformed RSS {url}: {getattr(feed,'bozo_exception','')}")
            for entry in feed.entries:
                title=(entry.get("title") or "").strip()
                if not title: continue
                rows.append({"title":title,"summary":entry.get("summary",entry.get("description","")),
                             "link":entry.get("link",""),"published":entry.get("published",entry.get("updated","")),
                             "date":_published_date(entry),"available_date":_available_session_date(entry.get("published",entry.get("updated",""))),"source":source,"feed_url":url})
        except Exception as e: print(f"  [error] feed {url}: {e}")
    return rows


def _boundary_match(text, alias):
    # Acronyms must match token boundaries; company names can match normalized tokens.
    text_norm=re.sub(r"[^a-z0-9]+"," ",text.lower()).strip()
    alias_norm=re.sub(r"[^a-z0-9]+"," ",alias.lower()).strip()
    if not alias_norm: return False
    return f" {alias_norm} " in f" {text_norm} "


def match_tickers(text, aliases=COMPANY_ALIASES):
    matched=[]
    for ticker,names in aliases.items():
        if any(_boundary_match(text,name) for name in names):
            matched.append(ticker)
    return matched


def build_news_dataframe(rows):
    records=[]
    for row in rows:
        title=(row.get("title") or "").strip()
        summary=(row.get("summary") or "").strip()
        # Match both title and summary to avoid missing ticker-specific article context.
        matched=match_tickers(f"{title} {summary}")
        for ticker in matched:
            records.append({"date":row.get("date") or _published_date(row),"available_date":row.get("available_date") or _available_session_date(row.get("published","")),"ticker":ticker,
                "headline":title,"summary":summary,"link":row.get("link",""),
                "source":row.get("source",""),"published":row.get("published",""),
                "feed_url":row.get("feed_url","")})
    cols=["date","available_date","ticker","headline","summary","link","source","published","feed_url"]
    return pd.DataFrame(records,columns=cols).drop_duplicates(["date","ticker","headline"])


def main():
    rows=fetch_raw_headlines()
    print(f"Pulled {len(rows)} raw headlines from {len(RSS_FEEDS)} feeds")
    df=build_news_dataframe(rows)
    print(f"{len(df)} headline-company matches")
    os.makedirs(DATA_RAW_NEWS,exist_ok=True)
    out=os.path.join(DATA_RAW_NEWS,f"news_{dt.date.today().isoformat()}.csv")
    df.to_csv(out,index=False); print(f"Saved -> {out}")
    master_path=os.path.join(DATA_RAW_NEWS,"news_master.csv")
    if os.path.exists(master_path):
        master=pd.read_csv(master_path)
        combined=pd.concat([master,df],ignore_index=True)
        combined=combined.drop_duplicates(subset=["ticker","headline"],keep="last")
    else: combined=df
    combined.to_csv(master_path,index=False)
    print(f"Master news file updated -> {master_path} ({len(combined)} rows)")


if __name__=="__main__": main()
