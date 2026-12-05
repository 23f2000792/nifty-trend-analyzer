"""Provider adapters and append-only normalized archive for point-in-time news.

Alpha Vantage NEWS_SENTIMENT is an optional provider adapter. API access,
historical range availability and limits depend on the user's API plan.
Provider-specific response data is normalized; this module never fabricates
backfill from RSS snapshots.
"""
from __future__ import annotations
import hashlib, json, os
from datetime import datetime, time, timedelta
from zoneinfo import ZoneInfo
import pandas as pd

IST=ZoneInfo("Asia/Kolkata")
UTC=ZoneInfo("UTC")

def canonical_hash(title, url, body=""):
    raw="|".join([(url or "").strip().lower(),(title or "").strip().lower(),(body or "").strip()])
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()

def _parse_utc(value):
    if not value: return None
    try:
        stamp=pd.Timestamp(value)
        if stamp.tzinfo is None: stamp=stamp.tz_localize("UTC")
        return stamp.tz_convert("UTC")
    except Exception: return None

def nse_session_available_at(published_at, calendar=None):
    """Return first NSE session date at whose open the article is eligible.

    Uses exchange_calendars (XNSE) when installed. Publication at/after
    15:30 IST is not eligible for that close; pre-open/after-hours articles
    roll to next valid session. If calendar package is unavailable, fail
    closed and return None rather than silently pretending weekdays are NSE
    trading sessions.
    """
    stamp=_parse_utc(published_at)
    if stamp is None: return None
    local=stamp.tz_convert(IST)
    cutoff=time(15,30)
    base=pd.Timestamp(local.date())
    if local.time() >= cutoff:
        base += pd.Timedelta(days=1)
    try:
        import exchange_calendars as xc
        cal=calendar or xc.get_calendar("XNSE")
        # find next valid session on/after base; convert to normalized session date
        sessions=cal.sessions_in_range(base, base+pd.Timedelta(days=14))
        if len(sessions)==0: return None
        return pd.Timestamp(sessions[0]).date().isoformat()
    except Exception:
        return None

def normalize_provider_article(article, provider, ticker_map=None):
    """Map provider normalized article dict to stable schema."""
    published=article.get("published_at") or article.get("time_published")
    title=(article.get("title") or "").strip()
    url=(article.get("url") or article.get("link") or "").strip()
    body=(article.get("summary") or article.get("text") or "").strip()
    ticker_map=ticker_map or {}
    entities=article.get("entities") or article.get("ticker_sentiment") or []
    resolved=[]
    for ent in entities:
        symbol=(ent.get("symbol") or ent.get("ticker") or "").upper()
        issuer_id=ent.get("issuer_id") or ent.get("entity_id") or ent.get("isin")
        relevance=ent.get("relevance_score") or ent.get("relevance")
        if symbol:
            resolved.append({"symbol":symbol,"issuer_id":issuer_id,
                            "relevance":float(relevance) if relevance not in (None,"") else None})
    return {
      "article_id":article.get("article_id") or article.get("id") or canonical_hash(title,url,body),
      "content_hash":canonical_hash(title,url,body),"provider":provider,
      "published_at_utc":str(_parse_utc(published)) if _parse_utc(published) is not None else None,
      "first_seen_at_utc":datetime.now(UTC).isoformat(),
      "available_session_date":nse_session_available_at(published),
      "title":title,"summary":body,"canonical_url":url,
      "source":article.get("source") or article.get("source_name"),
      "entities":json.dumps(resolved,ensure_ascii=False),
      "entity_resolution_status":"provider_entity" if resolved else "unresolved",
      "raw_json":json.dumps(article,ensure_ascii=False,default=str)
    }

class AlphaVantageNewsSentiment:
    """Alpha Vantage historical/current news adapter; requires API key.

    endpoint docs: https://www.alphavantage.co/documentation/#news sentiment
    """
    BASE="https://www.alphavantage.co/query"
    def __init__(self, api_key, session=None):
        if not api_key: raise ValueError("ALPHAVANTAGE_API_KEY is required")
        self.api_key=api_key
        if session is None:
            import requests
            session=requests.Session()
        self.session=session
    def fetch(self, tickers=None, time_from=None, time_to=None, limit=1000):
        params={"function":"NEWS_SENTIMENT","apikey":self.api_key,"limit":min(int(limit),1000)}
        if tickers: params["tickers"]=",".join(tickers)
        if time_from: params["time_from"]=pd.Timestamp(time_from).strftime("%Y%m%dT%H%M")
        if time_to: params["time_to"]=pd.Timestamp(time_to).strftime("%Y%m%dT%H%M")
        response=self.session.get(self.BASE,params=params,timeout=45)
        response.raise_for_status()
        payload=response.json()
        if "feed" not in payload:
            raise RuntimeError("Provider response has no feed: "+str(payload.get("Note") or payload.get("Error Message") or payload))
        out=[]
        for item in payload["feed"]:
            out.append(normalize_provider_article({
              "article_id":item.get("id"),"title":item.get("title"),"url":item.get("url"),
              "published_at":item.get("time_published"),"summary":item.get("summary"),
              "source":item.get("source"),
              "ticker_sentiment":item.get("ticker_sentiment",[])
            },"alphavantage"))
        return out

def append_archive(records, path="data/raw/news/historical_news_archive.parquet"):
    """Append/dedupe immutable normalized articles by content_hash."""
    if not records: return 0
    new=pd.DataFrame(records)
    os.makedirs(os.path.dirname(path),exist_ok=True)
    if os.path.exists(path):
        old=pd.read_parquet(path)
        merged=pd.concat([old,new],ignore_index=True)
    else: merged=new
    merged=merged.drop_duplicates(subset=["content_hash"],keep="first")
    merged=merged.sort_values("published_at_utc",na_position="last")
    merged.to_parquet(path,index=False)
    return len(merged)
