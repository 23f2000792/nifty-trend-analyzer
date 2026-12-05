"""
config.py
Central configuration: Nifty 50 universe, news sources, feature/model params.

NOTE: Nifty 50 constituents are reviewed periodically by NSE Indices and DO
change over time. The list below was compiled and cross-checked against
live market-data sites in December 2026. Before relying on this for anything
beyond a portfolio demo, verify against the official NSE Indices factsheet:
https://www.niftyindices.com/indices/equity/broad-based-indices/nifty-50
"""
import os

# ticker (Yahoo Finance format, ".NS" suffix for NSE) -> company display name
NIFTY50 = {
    "RELIANCE.NS": "Reliance Industries",
    "TCS.NS": "Tata Consultancy Services",
    "HDFCBANK.NS": "HDFC Bank",
    "ICICIBANK.NS": "ICICI Bank",
    "BHARTIARTL.NS": "Bharti Airtel",
    "SBIN.NS": "State Bank of India",
    "INFY.NS": "Infosys",
    "BAJFINANCE.NS": "Bajaj Finance",
    "LT.NS": "Larsen & Toubro",
    "KOTAKBANK.NS": "Kotak Mahindra Bank",
    "HINDUNILVR.NS": "Hindustan Unilever",
    "AXISBANK.NS": "Axis Bank",
    "SUNPHARMA.NS": "Sun Pharmaceutical Industries",
    "ADANIPORTS.NS": "Adani Ports & SEZ",
    "MARUTI.NS": "Maruti Suzuki India",
    "M&M.NS": "Mahindra & Mahindra",
    "TITAN.NS": "Titan Company",
    "HCLTECH.NS": "HCL Technologies",
    "ITC.NS": "ITC",
    "ETERNAL.NS": "Eternal (Zomato)",
    "ADANIENT.NS": "Adani Enterprises",
    "ULTRACEMCO.NS": "UltraTech Cement",
    "JSWSTEEL.NS": "JSW Steel",
    "NTPC.NS": "NTPC",
    "BEL.NS": "Bharat Electronics",
    "BAJAJFINSV.NS": "Bajaj Finserv",
    "APOLLOHOSP.NS": "Apollo Hospitals Enterprise",
    "ASIANPAINT.NS": "Asian Paints",
    "BAJAJ-AUTO.NS": "Bajaj Auto",
    "BPCL.NS": "Bharat Petroleum Corporation",
    "BRITANNIA.NS": "Britannia Industries",
    "CIPLA.NS": "Cipla",
    "COALINDIA.NS": "Coal India",
    "EICHERMOT.NS": "Eicher Motors",
    "GRASIM.NS": "Grasim Industries",
    "HINDALCO.NS": "Hindalco Industries",
    "HDFCLIFE.NS": "HDFC Life Insurance",
    "HEROMOTOCO.NS": "Hero MotoCorp",
    "INDUSINDBK.NS": "IndusInd Bank",
    "DRREDDY.NS": "Dr Reddy's Laboratories",
    "DIVISLAB.NS": "Divi's Laboratories",
    "TATASTEEL.NS": "Tata Steel",
    "TATAMOTORS.NS": "Tata Motors",
    "TATACONSUM.NS": "Tata Consumer Products",
    "TECHM.NS": "Tech Mahindra",
    "WIPRO.NS": "Wipro",
    "ONGC.NS": "Oil & Natural Gas Corporation",
    "POWERGRID.NS": "Power Grid Corporation of India",
    "SBILIFE.NS": "SBI Life Insurance",
    "NESTLEIND.NS": "Nestle India",
}

# Benchmark index (Nifty 50 index itself) for backtest comparison
BENCHMARK_TICKER = "^NSEI"

# Simple alias map for matching company names inside free-text news headlines.
# Keep aliases short and distinctive to avoid false-positive matches.
COMPANY_ALIASES = {
    "RELIANCE.NS": ["Reliance Industries", "Reliance Jio", "RIL"],
    "TCS.NS": ["Tata Consultancy", "TCS"],
    "HDFCBANK.NS": ["HDFC Bank"],
    "ICICIBANK.NS": ["ICICI Bank"],
    "BHARTIARTL.NS": ["Bharti Airtel", "Airtel"],
    "SBIN.NS": ["State Bank of India", "SBI"],
    "INFY.NS": ["Infosys"],
    "BAJFINANCE.NS": ["Bajaj Finance"],
    "LT.NS": ["Larsen & Toubro", "L&T"],
    "KOTAKBANK.NS": ["Kotak Mahindra Bank", "Kotak Bank"],
    "HINDUNILVR.NS": ["Hindustan Unilever", "HUL"],
    "AXISBANK.NS": ["Axis Bank"],
    "SUNPHARMA.NS": ["Sun Pharma"],
    "ADANIPORTS.NS": ["Adani Ports"],
    "MARUTI.NS": ["Maruti Suzuki", "Maruti"],
    "M&M.NS": ["Mahindra & Mahindra", "M&M"],
    "TITAN.NS": ["Titan Company", "Titan"],
    "HCLTECH.NS": ["HCL Technologies", "HCL Tech"],
    "ITC.NS": ["ITC Ltd", "ITC Limited"],
    "ETERNAL.NS": ["Eternal", "Zomato"],
    "ADANIENT.NS": ["Adani Enterprises"],
    "ULTRACEMCO.NS": ["UltraTech Cement"],
    "JSWSTEEL.NS": ["JSW Steel"],
    "NTPC.NS": ["NTPC"],
    "BEL.NS": ["Bharat Electronics"],
    "BAJAJFINSV.NS": ["Bajaj Finserv"],
    "APOLLOHOSP.NS": ["Apollo Hospitals"],
    "ASIANPAINT.NS": ["Asian Paints"],
    "BAJAJ-AUTO.NS": ["Bajaj Auto"],
    "BPCL.NS": ["Bharat Petroleum", "BPCL"],
    "BRITANNIA.NS": ["Britannia"],
    "CIPLA.NS": ["Cipla"],
    "COALINDIA.NS": ["Coal India"],
    "EICHERMOT.NS": ["Eicher Motors"],
    "GRASIM.NS": ["Grasim"],
    "HINDALCO.NS": ["Hindalco"],
    "HDFCLIFE.NS": ["HDFC Life"],
    "HEROMOTOCO.NS": ["Hero MotoCorp"],
    "INDUSINDBK.NS": ["IndusInd Bank"],
    "DRREDDY.NS": ["Dr Reddy", "Dr. Reddy"],
    "DIVISLAB.NS": ["Divi's Laboratories", "Divis Labs"],
    "TATASTEEL.NS": ["Tata Steel"],
    "TATAMOTORS.NS": ["Tata Motors"],
    "TATACONSUM.NS": ["Tata Consumer"],
    "TECHM.NS": ["Tech Mahindra"],
    "WIPRO.NS": ["Wipro"],
    "ONGC.NS": ["ONGC", "Oil and Natural Gas"],
    "POWERGRID.NS": ["Power Grid"],
    "SBILIFE.NS": ["SBI Life"],
    "NESTLEIND.NS": ["Nestle India", "Nestle"],
}

# Free RSS feeds for Indian financial news (no API key required)
RSS_FEEDS = [
    "https://www.moneycontrol.com/rss/business.xml",
    "https://www.moneycontrol.com/rss/marketreports.xml",
    "https://economictimes.indiatimes.com/markets/stocks/rssfeeds/2146842.cms",
    "https://www.livemint.com/rss/markets",
    "https://www.business-standard.com/rss/markets-106.rss",
]

# Paths
DATA_RAW_OHLCV = "data/raw/ohlcv"
DATA_RAW_NEWS = "data/raw/news"
DATA_PROCESSED = "data/processed"
MODELS_DIR = "models"
REPORTS_DIR = "reports"

# Modeling params
LOOKBACK_DAYS = 730          # ~2 years of daily history to fetch
TOP_N_PICKS = 5              # how many stocks to surface as "today's top picks"
RANDOM_STATE = 42

# Sentiment backend: "vader" (lightweight, pure Python, fits comfortably in
# Streamlit Community Cloud's free-tier memory, runs in seconds) or "finbert"
# (a finance-tuned BERT model, more accurate but needs torch and transformers
# plus about 400MB of weights, better suited to a local machine or a GitHub
# Actions runner than a memory-capped free web container). Override with the
# SENTIMENT_BACKEND environment variable without touching this file, e.g.
# SENTIMENT_BACKEND=finbert python scripts/run_pipeline.py
SENTIMENT_BACKEND = os.environ.get("SENTIMENT_BACKEND", "finbert").lower()

# How often the live Streamlit app re-runs the full pipeline on its own, in
# hours. A visit within this window reuses the last run; a visit after it
# triggers a fresh run automatically, with no manual step and no GitHub
# Actions dependency. Override with PIPELINE_REFRESH_HOURS.
PIPELINE_REFRESH_HOURS = float(os.environ.get("PIPELINE_REFRESH_HOURS", "6"))


# Optional historical news provider. Keep credentials in environment/secrets.
NEWS_PROVIDER = os.environ.get("NEWS_PROVIDER", "rss").lower()
ALPHAVANTAGE_API_KEY = os.environ.get("ALPHAVANTAGE_API_KEY", "")
# Provider entity IDs should be verified/maintained here, not inferred from fuzzy names.
# Populate with vendor canonical issuer IDs (and ISIN where available) after validation.
ISSUER_ENTITY_IDS = {
    # "RELIANCE.NS": {"provider_id": "...", "isin": "INE002A01018"},
}
