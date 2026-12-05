"""
app.py
Dashboard for the Nifty 50 Trend Analyzer.

The app refreshes its own data. On a visit, it checks how long ago the
pipeline last ran; past config.PIPELINE_REFRESH_HOURS it fetches fresh
prices and news, rescores sentiment, retrains the model and reruns the
backtest automatically, then caches the result for the next visitors.
No manual run, no local terminal, and no GitHub Actions dependency.

Run:
    streamlit run app.py
"""
import os
import html
import time
import joblib
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

from config import NIFTY50, MODELS_DIR, DATA_PROCESSED, TOP_N_PICKS, PIPELINE_REFRESH_HOURS, SENTIMENT_BACKEND
from src.features import FEATURE_COLUMNS
from src.model import predict_latest, clean_numeric_features
from src.explain import explain_predictions, top_drivers_text
from src.pipeline import run_full_pipeline

st.set_page_config(
    page_title="Nifty 50 | Market Intelligence",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="collapsed",
)

ACCENT = "#0F766E"
ACCENT_SOFT = "#CCFBF1"
SUCCESS = "#059669"
ERROR = "#DC2626"
MUTED = "#64748B"
BORDER = "#E2E8F0"
INK = "#0B1220"
SURFACE = "#FFFFFF"
CANVAS = "#F4F7FB"


BASE_CSS = f"""
<style>
#MainMenu, header[data-testid="stHeader"], footer {{ visibility: hidden; height: 0; }}

html, body, [class*="css"] {{
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
}}

.block-container {{
    max-width: 1180px;
    padding-top: 2.25rem;
    padding-bottom: 3rem;
}}

body {{ background-color: {CANVAS}; }}

.page-title {{
    font-size: 30px;
    font-weight: 700;
    color: {INK};
    letter-spacing: -0.01em;
    margin-bottom: 2px;
}}
.page-subtitle {{
    font-size: 14px;
    color: {MUTED};
    margin-bottom: 20px;
}}

.notice-card {{
    background: {ACCENT_SOFT};
    border-radius: 12px;
    padding: 14px 18px;
    font-size: 13px;
    color: #1E3A8A;
    line-height: 1.55;
    margin-bottom: 20px;
}}
.notice-card strong {{ font-weight: 600; }}

.status-row {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    font-size: 12px;
    color: {MUTED};
    margin-bottom: 24px;
    padding-bottom: 14px;
    border-bottom: 1px solid {BORDER};
}}
.status-dot {{
    display: inline-block;
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: {SUCCESS};
    margin-right: 7px;
}}

.section-label {{
    font-size: 12px;
    font-weight: 600;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: {MUTED};
    margin-top: 6px;
    margin-bottom: 10px;
}}

.kpi-grid {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 16px;
    margin-bottom: 28px;
}}
@media (max-width: 900px) {{
    .kpi-grid {{ grid-template-columns: repeat(2, 1fr); }}
}}
.kpi-card {{
    background: {SURFACE};
    border: 1px solid {BORDER};
    border-radius: 14px;
    padding: 18px 20px;
}}
.kpi-label {{
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: {MUTED};
    margin-bottom: 8px;
}}
.kpi-value {{
    font-size: 32px;
    font-weight: 800;
    color: {INK};
    font-variant-numeric: tabular-nums;
    line-height: 1.1;
}}
.kpi-context {{
    font-size: 12px;
    color: {MUTED};
    margin-top: 6px;
}}
.kpi-delta-up {{ color: {SUCCESS}; font-weight: 600; }}
.kpi-delta-down {{ color: {ERROR}; font-weight: 600; }}

.panel {{
    background: {SURFACE};
    border: 1px solid {BORDER};
    border-radius: 14px;
    padding: 22px 24px;
    margin-bottom: 24px;
}}

table.picks-table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 13px;
}}
table.picks-table th {{
    text-align: left;
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 0.05em;
    text-transform: uppercase;
    color: {MUTED};
    padding: 8px 10px;
    border-bottom: 1px solid {BORDER};
}}
table.picks-table td {{
    padding: 12px 10px;
    border-bottom: 1px solid {BORDER};
    color: {INK};
    vertical-align: middle;
}}
table.picks-table tr:last-child td {{ border-bottom: none; }}
.company-name {{ font-weight: 600; color: {INK}; }}
.ticker-sub {{ font-size: 11px; color: {MUTED}; }}

.prob-cell {{ display: flex; align-items: center; gap: 10px; min-width: 150px; }}
.prob-track {{
    position: relative;
    flex: 1;
    height: 6px;
    background: {BORDER};
    border-radius: 3px;
    overflow: hidden;
}}
.prob-fill {{
    position: absolute;
    left: 0; top: 0; bottom: 0;
    background: {ACCENT};
    border-radius: 3px;
}}
.prob-value {{ font-weight: 600; font-variant-numeric: tabular-nums; width: 46px; text-align: right; }}

.tag {{
    display: inline-block;
    font-size: 11px;
    font-weight: 600;
    padding: 2px 8px;
    border-radius: 999px;
}}
.tag-positive {{ background: #DCFCE7; color: #166534; }}
.tag-neutral {{ background: #F1F5F9; color: {MUTED}; }}
.tag-negative {{ background: #FEE2E2; color: #991B1B; }}

.driver-text {{ font-size: 12px; color: {MUTED}; }}

.footer-note {{
    font-size: 12px;
    color: {MUTED};
    text-align: center;
    margin-top: 36px;
}}
.footer-note a {{ color: {ACCENT}; text-decoration: none; }}
/* Premium dashboard finish */
.stApp {{ background: radial-gradient(circle at 8% 0%, #e6f7f4 0, transparent 28%), {CANVAS}; }}
.block-container {{ max-width: 1440px; padding-top: 2rem; padding-left: clamp(1rem,3vw,2.8rem); padding-right: clamp(1rem,3vw,2.8rem); }}
.page-title {{ font-size: clamp(32px, 3.7vw, 50px); letter-spacing: -0.045em; font-weight: 800;
  background: linear-gradient(100deg, #0b1220 12%, #0f766e 78%); -webkit-background-clip: text;
  -webkit-text-fill-color: transparent; }}
.page-subtitle {{ font-size: 15px; line-height: 1.75; max-width: 900px; color:#526174; }}
.notice-card {{ border: 1px solid #99f6e4; background: linear-gradient(120deg,#ecfdf5,#f0fdfa);
  color: #115e59; border-radius: 16px; padding: 16px 20px; }}
.kpi-card {{ border: 1px solid rgba(203,213,225,.75); border-radius: 18px; padding: 21px 22px;
  box-shadow: 0 8px 28px rgba(15,23,42,.045); transition: transform .18s ease, box-shadow .18s ease; }}
.kpi-card:hover {{ transform: translateY(-2px); box-shadow: 0 14px 34px rgba(15,23,42,.08); }}
.kpi-value {{ letter-spacing: -.04em; }}
.panel {{ border: 1px solid rgba(203,213,225,.8); border-radius: 20px; padding: 24px;
  box-shadow: 0 8px 30px rgba(15,23,42,.04); }}
.section-label {{ color: #0f766e; letter-spacing: .12em; }}
.status-row {{ background: rgba(255,255,255,.7); border: 1px solid #e2e8f0; border-radius: 14px;
  padding: 13px 16px; }}
div[data-testid="stTabs"] button {{ font-weight: 650; }}
div[data-testid="stTabs"] button[aria-selected="true"] {{ color: #0f766e; }}
.stButton button {{ border-radius: 12px; border: 1px solid #0f766e; font-weight: 650; }}
.stButton button[kind="primary"] {{ background: #0f766e; }}
div[data-testid="stTabs"] {{ margin-top: 1.2rem; }}
div[data-testid="stTabs"] button {{ padding: .8rem 1rem; font-size: 14px; }}
div[data-testid="stVerticalBlockBorderWrapper"] {{ border-radius: 20px; border-color: #dce5ee; background: rgba(255,255,255,.82); }}
div[data-testid="stSlider"] label, div[data-testid="stSelectbox"] label {{ color:#526174; font-weight:650; }}
[data-testid="stPlotlyChart"] {{ border-radius:16px; overflow:hidden; }}
</style>
"""


@st.cache_resource(ttl=PIPELINE_REFRESH_HOURS * 3600, show_spinner=False)
def ensure_fresh_data():
    """Runs the full pipeline once per PIPELINE_REFRESH_HOURS window. The
    Streamlit cache keys this call on nothing but time, so every visitor
    within the window shares the same cached run, and the first visitor
    after it expires pays the cost of a fresh one. Returns the time the
    run finished, used to show "last updated" in the header. A failed
    run (a network hiccup fetching prices or news) is reported rather
    than crashing the page, and the dashboard falls back to whatever
    data is already on disk from an earlier run."""
    try:
        run_full_pipeline()
        return time.time(), None
    except Exception as exc:
        existing = os.path.exists(os.path.join(DATA_PROCESSED, "features.csv"))
        fallback_note = "showing the last successful run" if existing else "no earlier run is available yet"
        return time.time(), f"The latest refresh failed ({exc}); {fallback_note}."


def relative_time(epoch_seconds):
    delta = time.time() - epoch_seconds
    if delta < 60:
        return "just now"
    if delta < 3600:
        minutes = int(delta // 60)
        return f"{minutes} minute{'s' if minutes != 1 else ''} ago"
    if delta < 86400:
        hours = int(delta // 3600)
        return f"{hours} hour{'s' if hours != 1 else ''} ago"
    days = int(delta // 86400)
    return f"{days} day{'s' if days != 1 else ''} ago"


@st.cache_data(ttl=PIPELINE_REFRESH_HOURS * 3600)
def load_features(_version):
    path = os.path.join(DATA_PROCESSED, "features.csv")
    if not os.path.exists(path):
        return None
    return pd.read_csv(path, parse_dates=["Date"])


@st.cache_resource(ttl=PIPELINE_REFRESH_HOURS * 3600)
def load_model(_version):
    path = os.path.join(MODELS_DIR, "xgb_model.pkl")
    if not os.path.exists(path):
        return None
    return joblib.load(path)


@st.cache_data(ttl=PIPELINE_REFRESH_HOURS * 3600)
def load_backtest(_version):
    path = os.path.join(DATA_PROCESSED, "backtest_results.csv")
    if not os.path.exists(path):
        return None
    return pd.read_csv(path, parse_dates=["Date"])


@st.cache_data(ttl=PIPELINE_REFRESH_HOURS * 3600)
def load_fold_metrics(_version):
    path = os.path.join(MODELS_DIR, "walk_forward_metrics.csv")
    if not os.path.exists(path):
        return None
    return pd.read_csv(path)


def sentiment_tag(score):
    if score > 0.1:
        return '<span class="tag tag-positive">Positive</span>'
    if score < -0.1:
        return '<span class="tag tag-negative">Negative</span>'
    return '<span class="tag tag-neutral">Neutral</span>'


def kpi_card(label, value, context="", delta_class=""):
    delta_html = f'<div class="kpi-context {delta_class}">{context}</div>' if context else ""
    return f"""
    <div class="kpi-card">
        <div class="kpi-label">{html.escape(label)}</div>
        <div class="kpi-value">{value}</div>
        {delta_html}
    </div>
    """


def render_html_component(fragment, height=190, scrolling=False):
    """Render isolated HTML with styles included; component iframes do not inherit app CSS."""
    css = """
    <style>
      * { box-sizing:border-box; font-family:Inter,-apple-system,BlinkMacSystemFont,'Segoe UI',Arial,sans-serif; }
      body { margin:0; padding:3px; color:#0b1220; background:transparent; font-size:14px; }
      table, td, th { color:#172033; }
      .kpi-grid { display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:16px; margin:0; }
      .kpi-grid.three { grid-template-columns:repeat(3,minmax(0,1fr)); }
      .kpi-card { min-height:124px; background:linear-gradient(160deg,#fff 0%,#fbfdff 100%); border:1px solid #dce5ee; border-radius:17px; padding:20px; box-shadow:0 5px 20px rgba(15,23,42,.045); overflow:hidden; }
      .kpi-label { font-size:11px; line-height:1.45; font-weight:700; letter-spacing:.075em; text-transform:uppercase; color:#64748b; margin-bottom:9px; }
      .kpi-value { font-size:clamp(25px,2.4vw,34px); line-height:1.15; font-weight:800; color:#0b1220; overflow-wrap:anywhere; }
      .kpi-context { font-size:12px; line-height:1.45; color:#64748b; margin-top:7px; }
      .kpi-delta-up { color:#059669; font-weight:700; } .kpi-delta-down { color:#dc2626; font-weight:700; }
      .panel { background:#fff; border:1px solid #dce5ee; border-radius:15px; padding:18px; }
      table.picks-table { width:100%; border-collapse:separate; border-spacing:0; font-size:13px; }
      table.picks-table th { text-align:left; font-size:11px; line-height:1.4; font-weight:750; letter-spacing:.04em; text-transform:uppercase; color:#526174; background:#f6f9fc; padding:12px 10px; border-bottom:1px solid #dce5ee; white-space:nowrap; }
      table.picks-table td { padding:15px 12px; border-bottom:1px solid #e8edf3; color:#172033; vertical-align:middle; line-height:1.45; }
      table.picks-table tr:last-child td { border-bottom:0; }
      .company-name { font-weight:700; color:#0b1220; } .ticker-sub { font-size:11px; color:#64748b; margin-top:2px; }
      .prob-cell { display:flex; align-items:center; gap:9px; min-width:145px; }
      .prob-track { position:relative; flex:1; height:7px; background:#e2e8f0; border-radius:9px; overflow:hidden; }
      .prob-fill { position:absolute; inset:0 auto 0 0; background:#0f766e; border-radius:9px; }
      .prob-value { font-weight:750; font-variant-numeric:tabular-nums; width:46px; text-align:right; }
      .tag { display:inline-block; font-size:11px; font-weight:700; padding:4px 9px; border-radius:999px; }
      .tag-positive { background:#dcfce7; color:#166534; } .tag-neutral { background:#f1f5f9; color:#475569; } .tag-negative { background:#fee2e2; color:#991b1b; }
      .driver-text { font-size:12px; line-height:1.55; color:#526174; min-width:260px; }
      @media(max-width:850px) { .kpi-grid,.kpi-grid.three { grid-template-columns:repeat(2,minmax(0,1fr)); } }
    </style>
    """
    components.html(css + fragment, height=height, scrolling=scrolling)


def render_header():
    st.markdown(BASE_CSS, unsafe_allow_html=True)
    st.markdown('<div style="font-size:11px;font-weight:800;letter-spacing:.18em;color:#0f766e;margin-bottom:8px;">MARKET INTELLIGENCE / INDIA</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-title">Nifty 50 Trend Analyzer</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="page-subtitle">News sentiment, technical and fundamental signals, '
        "backtested against the Nifty 50 index.</div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="notice-card"><strong>Educational project, not financial advice.</strong> '
        "Markets are close to efficient and next-day stock moves are inherently noisy. This "
        "project is evaluated by its backtested performance against a benchmark, not treated "
        "as a trading signal.</div>",
        unsafe_allow_html=True,
    )


def render_status_row(last_run_epoch, error_note=None):
    col1, col2 = st.columns([5, 1])
    with col1:
        age = relative_time(last_run_epoch)
        backend_label = "VADER" if SENTIMENT_BACKEND == "vader" else "FinBERT"
        st.markdown(
            f'<div class="status-row">'
            f'<span><span class="status-dot"></span>Data refreshed {age} '
            f"&middot; sentiment scored with {backend_label} "
            f"&middot; refreshes automatically every {PIPELINE_REFRESH_HOURS:g} hours</span>"
            f"</div>",
            unsafe_allow_html=True,
        )
        if error_note:
            st.markdown(
                f'<div class="driver-text" style="margin-bottom: 16px;">{html.escape(error_note)}</div>',
                unsafe_allow_html=True,
            )
    with col2:
        if st.button("Refresh now", use_container_width=True):
            ensure_fresh_data.clear()
            st.rerun()


def render_kpi_band(features_df, model, fold_metrics, backtest_df):
    if features_df is None or model is None:
        return

    latest = features_df.sort_values("Date").groupby("ticker").tail(1).copy()
    estimator = model["model"] if isinstance(model, dict) else model
    model_cols = list(model.get("features", FEATURE_COLUMNS)) if isinstance(model, dict) else list(getattr(model, "feature_names_in_", FEATURE_COLUMNS))
    model_cols = [c for c in model_cols if c in latest.columns]
    if not model_cols:
        st.warning("Model artifact feature schema does not match the feature table.")
        return
    latest["prob_up"] = estimator.predict_proba(clean_numeric_features(latest[model_cols]))[:, 1]
    top_row = latest.sort_values("prob_up", ascending=False).iloc[0]
    top_company = NIFTY50.get(top_row["ticker"], top_row["ticker"])

    cards = [
        kpi_card(
            "Top ranked stock",
            f"{top_row['prob_up'] * 100:.1f}%",
            context=f"{top_company} &middot; P(up tomorrow)",
        )
    ]

    if fold_metrics is not None and len(fold_metrics):
        mean_acc = fold_metrics["accuracy"].mean()
        mean_auc = fold_metrics["roc_auc"].mean()
        cards.append(
            kpi_card(
                "Walk-forward accuracy",
                f"{mean_acc * 100:.1f}%",
                context=f"Mean ROC-AUC {mean_auc:.2f} across {len(fold_metrics)} folds",
            )
        )
    else:
        cards.append(kpi_card("Walk-forward accuracy", "Pending", context="Waiting on first pipeline run"))

    if backtest_df is not None and len(backtest_df):
        strat_total = backtest_df["strategy_cum"].iloc[-1] - 1
        bench_total = backtest_df["bench_cum"].iloc[-1] - 1
        edge = strat_total - bench_total
        delta_class = "kpi-delta-up" if edge >= 0 else "kpi-delta-down"
        sign = "+" if edge >= 0 else ""
        cards.append(
            kpi_card(
                "Strategy return (backtest)",
                f"{strat_total * 100:.1f}%",
                context=f"{sign}{edge * 100:.1f} pts vs Nifty 50",
                delta_class=delta_class,
            )
        )
    else:
        cards.append(kpi_card("Strategy return (backtest)", "Pending", context="Waiting on first pipeline run"))

    names_with_news = int((pd.to_numeric(latest.get("has_news", 0), errors="coerce").fillna(0) > 0).sum()) if "has_news" in latest else int((pd.to_numeric(latest["news_count"], errors="coerce").fillna(0) > 0).sum())
    cards.append(
        kpi_card(
            "Names with news",
            f"{names_with_news}",
            context="Constituents with at least one matched headline",
        )
    )

    kpi_html = f'<div class="kpi-grid">{"".join(cards)}</div>'
    # Render custom card HTML in an isolated iframe to prevent Markdown parser
    # from exposing raw fragments as literal text on newer Streamlit versions.
    render_html_component(kpi_html, height=150, scrolling=False)


def render_top_picks(features_df, model):
    st.markdown('<div class="section-label">Today\'s top picks</div>', unsafe_allow_html=True)

    if features_df is None or model is None:
        st.markdown(
            '<div class="panel"><span class="driver-text">The first data refresh is still '
            "running. This page will update automatically once it finishes.</span></div>",
            unsafe_allow_html=True,
        )
        return

    n = st.slider("Number of picks", min_value=3, max_value=15, value=TOP_N_PICKS, label_visibility="collapsed")

    try:
        estimator = model["model"] if isinstance(model, dict) else model
        cols = list(model.get("features", FEATURE_COLUMNS)) if isinstance(model, dict) else list(getattr(model, "feature_names_in_", FEATURE_COLUMNS))
        picks, shap_values = explain_predictions(model, features_df, feature_cols=cols, top_n=n)
        reasons = top_drivers_text(picks, shap_values, feature_cols=cols)
    except Exception:
        picks = predict_latest(model, features_df, top_n=n)
        reasons = [""] * len(picks)

    rows = []
    for i, row in picks.reset_index(drop=True).iterrows():
        company = html.escape(str(NIFTY50.get(row["ticker"], row["ticker"])))
        ticker = html.escape(str(row["ticker"]))
        prob = row["prob_up"] * 100
        rsi = row.get("rsi_14", float("nan"))
        macd = row.get("macd_diff", float("nan"))
        sentiment = row.get("sentiment_score", 0.0)
        driver = html.escape(reasons[i]) if reasons[i] else "No dominant driver"

        rows.append(f"""
        <tr>
            <td>{i + 1}</td>
            <td><div class="company-name">{company}</div><div class="ticker-sub">{ticker}</div></td>
            <td>
                <div class="prob-cell">
                    <div class="prob-track"><div class="prob-fill" style="width:{prob:.1f}%"></div></div>
                    <div class="prob-value">{prob:.1f}%</div>
                </div>
            </td>
            <td>{rsi:.1f}</td>
            <td>{macd:+.3f}</td>
            <td>{sentiment_tag(sentiment)}</td>
            <td class="driver-text">{driver}</td>
        </tr>
        """)

    table_html = f"""
    <div class="panel">
    <table class="picks-table">
        <thead>
            <tr>
                <th>Rank</th>
                <th>Company</th>
                <th>P(up tomorrow)</th>
                <th>RSI (14)</th>
                <th>MACD momentum</th>
                <th>News sentiment</th>
                <th>Key drivers</th>
            </tr>
        </thead>
        <tbody>
            {"".join(rows)}
        </tbody>
    </table>
    </div>
    """
    # Use an HTML component for complex table markup; st.markdown may expose
    # nested fragments as literal source depending on Streamlit version.
    render_html_component(table_html, height=min(760, max(460, 145 + 68 * len(rows))), scrolling=True)


def style_fig(fig, height=380):
    fig.update_layout(
        height=height,
        margin=dict(l=10, r=10, t=10, b=10),
        plot_bgcolor=SURFACE,
        paper_bgcolor=SURFACE,
        font=dict(family="-apple-system, Segoe UI, Roboto, sans-serif", color=INK, size=12),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        xaxis=dict(showgrid=False, linecolor=BORDER, tickfont=dict(color=MUTED)),
        yaxis=dict(showgrid=True, gridcolor=BORDER, zeroline=False, tickfont=dict(color=MUTED)),
    )
    return fig


def render_backtest(backtest_df):
    st.markdown('<div class="section-label">Backtest: strategy vs Nifty 50 index</div>', unsafe_allow_html=True)

    if backtest_df is None:
        st.markdown(
            '<div class="panel"><span class="driver-text">The first data refresh is still '
            "running. Backtest results will appear here once it finishes.</span></div>",
            unsafe_allow_html=True,
        )
        return

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=backtest_df["Date"], y=backtest_df["strategy_cum"],
        name="Strategy (top-N picks)", mode="lines",
        line=dict(color=ACCENT, width=2.5),
    ))
    fig.add_trace(go.Scatter(
        x=backtest_df["Date"], y=backtest_df["bench_cum"],
        name="Nifty 50 index", mode="lines",
        line=dict(color=MUTED, width=1.75, dash="dash"),
    ))
    fig = style_fig(fig, height=400)
    fig.update_yaxes(title_text="Growth of 1 (reinvested)", tickformat=".2f")
    fig.update_xaxes(rangeslider_visible=True)
    fig.update_layout(hovermode="x unified")

    with st.container(border=True):
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    strat_total = backtest_df["strategy_cum"].iloc[-1] - 1
    bench_total = backtest_df["bench_cum"].iloc[-1] - 1
    hit_rate = (backtest_df["strategy_return"] > backtest_df["bench_return"]).mean()

    cards = [
        kpi_card("Strategy total return", f"{strat_total * 100:.1f}%"),
        kpi_card("Nifty 50 total return", f"{bench_total * 100:.1f}%"),
        kpi_card("Days strategy beat index", f"{hit_rate * 100:.1f}%"),
    ]
    metrics_html = f'<div class="kpi-grid three">{"".join(cards)}</div>'
    render_html_component(metrics_html, height=150, scrolling=False)

    bt = backtest_df.copy().sort_values("Date")
    if "strategy_return" in bt:
        bt["strategy_return"] = pd.to_numeric(bt["strategy_return"], errors="coerce").fillna(0)
        bt["drawdown"] = bt["strategy_cum"] / bt["strategy_cum"].cummax() - 1
        bt["rolling_sharpe_20"] = (bt["strategy_return"].rolling(20).mean() /
            bt["strategy_return"].rolling(20).std().replace(0, np.nan)) * np.sqrt(252)
        left, right = st.columns(2)
        with left:
            st.markdown("**Strategy drawdown**")
            dd = go.Figure(go.Scatter(x=bt["Date"],y=bt["drawdown"]*100,mode="lines",
                fill="tozeroy",line=dict(color="#c2414b",width=1.8),name="Drawdown"))
            dd.update_layout(yaxis_title="Drawdown (%)",height=300)
            st.plotly_chart(style_fig(dd,300),use_container_width=True)
        with right:
            st.markdown("**Rolling 20-session Sharpe**")
            rs = go.Figure(go.Scatter(x=bt["Date"],y=bt["rolling_sharpe_20"],mode="lines",
                line=dict(color="#2563eb",width=1.8),name="Rolling Sharpe"))
            rs.add_hline(y=0,line_dash="dot",line_color="#94a3b8")
            rs.update_layout(yaxis_title="Annualized Sharpe (rolling)",height=300)
            st.plotly_chart(style_fig(rs,300),use_container_width=True)
        st.markdown("**Daily return distribution**")
        hist=go.Figure()
        hist.add_trace(go.Histogram(x=bt["strategy_return"]*100,name="Strategy",opacity=.72,nbinsx=40))
        if "bench_return" in bt: hist.add_trace(go.Histogram(x=bt["bench_return"]*100,name="Nifty 50",opacity=.58,nbinsx=40))
        hist.update_layout(barmode="overlay",xaxis_title="Daily return (%)",yaxis_title="Sessions",height=300)
        st.plotly_chart(style_fig(hist,300),use_container_width=True)
    with st.expander("Fold-level validation metrics"):
        metrics_path=os.path.join(MODELS_DIR,"walk_forward_metrics.csv")
        if os.path.exists(metrics_path):
            fold=pd.read_csv(metrics_path)
            st.dataframe(fold,use_container_width=True,hide_index=True)
            st.download_button("Download fold metrics CSV",fold.to_csv(index=False),
                file_name="walk_forward_metrics.csv",mime="text/csv")
        else:
            st.caption("Fold metrics artifact not found. Run the research pipeline to generate it.")
    st.download_button("Download backtest CSV",backtest_df.to_csv(index=False),
        file_name="backtest_results.csv",mime="text/csv")


def render_stock_detail(features_df):
    st.markdown('<div class="section-label">Per-stock detail</div>', unsafe_allow_html=True)
    if features_df is None:
        return

    ticker = st.selectbox(
        "Choose a stock",
        options=sorted(features_df["ticker"].unique()),
        format_func=lambda t: f"{NIFTY50.get(t, t)} ({t})",
        label_visibility="collapsed",
    )
    stock_df = features_df[features_df["ticker"] == ticker].sort_values("Date")

    price_fig = go.Figure()
    price_fig.add_trace(go.Scatter(
        x=stock_df["Date"], y=stock_df["Close"], mode="lines",
        line=dict(color=ACCENT, width=2), name="Close price",
    ))
    price_fig = style_fig(price_fig, height=320)

    sentiment_fig = go.Figure()
    sentiment_fig.add_trace(go.Scatter(
        x=stock_df["Date"], y=stock_df["sentiment_score"], mode="lines",
        line=dict(color=ACCENT, width=2), name="News sentiment",
    ))
    sentiment_fig.add_hline(y=0, line_dash="dot", line_color=MUTED)
    sentiment_fig = style_fig(sentiment_fig, height=260)

    with st.container(border=True):
        st.caption(f"{NIFTY50.get(ticker, ticker)} · closing price history")
        st.plotly_chart(price_fig, use_container_width=True, config={"displayModeBar": False})

    with st.container(border=True):
        st.caption("Daily news sentiment · below zero = negative, above zero = positive")
        st.plotly_chart(sentiment_fig, use_container_width=True, config={"displayModeBar": False})



def render_market_pulse(features_df):
    """Interactive, data-driven overview with explicit missing-data handling."""
    st.markdown('<div class="section-label">Market breadth & data quality</div>', unsafe_allow_html=True)
    if features_df is None or features_df.empty:
        st.info("No feature dataset is available yet. Trigger a refresh or inspect deployment logs.")
        return
    d = features_df.copy()
    d["Date"] = pd.to_datetime(d["Date"], errors="coerce")
    d = d.replace([np.inf, -np.inf], np.nan).dropna(subset=["Date", "ticker"])
    if d.empty:
        st.warning("The feature file exists but contains no valid dated ticker observations.")
        return
    latest_date = d["Date"].max()
    age_days = max(0, (pd.Timestamp.now().normalize() - latest_date.normalize()).days)
    if age_days > 5:
        st.warning(f"Market data appears stale: latest feature date is {latest_date:%d %b %Y} ({age_days} calendar days old). Treat rankings as historical, not current.")
    latest = d[d["Date"] == latest_date].copy()
    prior_dates = sorted(d["Date"].dropna().unique())
    prior_date = prior_dates[-2] if len(prior_dates) > 1 else None
    prev = d[d["Date"] == prior_date].set_index("ticker") if prior_date is not None else pd.DataFrame()
    if not prev.empty:
        latest["prev_close"] = latest["ticker"].map(prev["Close"] if "Close" in prev else pd.Series(dtype=float))
        latest["daily_change_pct"] = (latest["Close"] / latest["prev_close"] - 1) * 100
    else:
        latest["daily_change_pct"] = np.nan
    latest["company"] = latest["ticker"].map(NIFTY50).fillna(latest["ticker"])
    valid_change = latest["daily_change_pct"].dropna()
    adv = int((valid_change > 0).sum()); dec = int((valid_change < 0).sum()); unchanged = int((valid_change == 0).sum())
    sentiment = pd.to_numeric(latest.get("sentiment_score", pd.Series(index=latest.index,dtype=float)), errors="coerce")
    news = pd.to_numeric(latest.get("has_news", latest.get("news_count", pd.Series(index=latest.index,dtype=float))), errors="coerce").fillna(0)
    cards = [
        kpi_card("Constituents covered", f"{latest['ticker'].nunique():,}", f"Latest feature date · {latest_date:%d %b %Y}"),
        kpi_card("Advancers / decliners", f"{adv} / {dec}", f"{unchanged} unchanged · from available close-to-close observations"),
        kpi_card("Mean sentiment", f"{sentiment.mean():+.3f}" if sentiment.notna().any() else "N/A", "Sentiment is experimental, not production ranker input"),
        kpi_card("Names with news", f"{int((news>0).sum()):,}", "Coverage indicator; transformed counts are not summed"),
    ]
    render_html_component('<div class="kpi-grid">'+"".join(cards)+"</div>",height=155)
    left,right=st.columns([1.25,1])
    with left:
        st.markdown("**Constituent daily moves**")
        movers=latest[["company","ticker","daily_change_pct"]].dropna().sort_values("daily_change_pct")
        if movers.empty:
            st.caption("Daily change unavailable: dataset does not contain a preceding session.")
        else:
            fig=go.Figure(go.Bar(x=movers["daily_change_pct"],y=movers["company"],orientation="h",
                                 marker_color=["#dc6b70" if x<0 else "#159b8a" for x in movers["daily_change_pct"]],
                                 hovertemplate="%{y}<br>%{x:.2f}%<extra></extra>"))
            fig.add_vline(x=0,line_color="#94a3b8")
            fig.update_layout(height=max(420,16*len(movers)),margin=dict(l=8,r=12,t=15,b=10),
                xaxis_title="Close-to-close change (%)",yaxis_title="",showlegend=False)
            st.plotly_chart(style_fig(fig,height=max(420,16*len(movers))),use_container_width=True)
    with right:
        st.markdown("**Sentiment distribution**")
        ss=latest["sentiment_score"] if "sentiment_score" in latest else pd.Series(dtype=float)
        ss=pd.to_numeric(ss,errors="coerce").dropna()
        if ss.empty:
            st.info("Sentiment scores are not present in this dataset.")
        else:
            fig=go.Figure(go.Histogram(x=ss,nbinsx=24,marker_color="#0f766e"))
            fig.update_layout(height=300,xaxis_title="Aggregated sentiment score",yaxis_title="Constituents")
            st.plotly_chart(style_fig(fig,300),use_container_width=True)
        st.markdown("**Coverage / completeness**")
        cols=[c for c in ["Close","rsi_14","macd","trailing_pe","sentiment_score","news_count"] if c in latest]
        quality=[]
        for c in cols:
            coverage=float(latest[c].notna().mean()*100)
            quality.append({"Field":c.replace("_"," ").title(),"Available":f"{coverage:.1f}%","Missing":int(latest[c].isna().sum())})
        if quality: st.dataframe(pd.DataFrame(quality),hide_index=True,use_container_width=True)
    st.markdown("**Latest constituent snapshot**")
    show=[c for c in ["company","ticker","Close","daily_change_pct","rsi_14","macd_diff","sentiment_score","news_count","trailing_pe"] if c in latest]
    display=latest[show].copy()
    display=display.rename(columns={"company":"Company","ticker":"Ticker","Close":"Close","daily_change_pct":"Daily change (%)","rsi_14":"RSI 14","macd_diff":"MACD delta","sentiment_score":"Sentiment","news_count":"Log news count","trailing_pe":"Trailing P/E"})
    for c in ["Daily change (%)","Sentiment","MACD delta","RSI 14","Trailing P/E"]:
        if c in display: display[c]=pd.to_numeric(display[c],errors="coerce").round(3)
    st.dataframe(display.sort_values("Daily change (%)",ascending=False,na_position="last"),
                 hide_index=True,use_container_width=True,height=440)
    st.download_button("Download current feature dataset (CSV)", d.to_csv(index=False),
        file_name="nifty50_features.csv", mime="text/csv")
    st.caption("Breadth and daily moves are computed from the available feature table, not an exchange-certified live feed. Missing observations are excluded rather than silently treated as zero.")


def render_methodology():
    with st.expander("Methodology and limitations"):
        st.markdown(f"""
**Pipeline**

1. Daily OHLCV for Nifty 50 stocks through `yfinance`.
2. Financial news headlines from free RSS feeds (Moneycontrol, Economic Times, LiveMint,
   Business Standard), matched to companies by name.
3. Headline sentiment scored with the **{SENTIMENT_BACKEND}** backend, aggregated to a
   daily per-stock score. The live app uses VADER by default to stay within Streamlit
   Community Cloud's free-tier memory; FinBERT is available locally or in CI for higher
   accuracy on financial language (`SENTIMENT_BACKEND=finbert`).
4. Features: RSI (14), MACD, price versus moving-average ratios, volatility, volume
   change, sector, P/E, plus the news sentiment score and headline count.
5. An XGBoost classifier predicts the probability that a stock closes up the next
   trading day.
6. Evaluated with walk-forward validation, training only on past data and testing on
   the following block, to avoid lookahead bias, and backtested against the Nifty 50
   index as the benchmark.
7. Each prediction carries a SHAP explanation naming the features that drove it.

**How the data stays current**

The app attempts a pipeline refresh when its in-process cache expires and a visitor loads
the page. This is not a durable scheduler: process restarts, ephemeral storage, provider
rate limits, and concurrent cold starts can affect refresh behavior. For production,
schedule ingestion/training outside the UI (GitHub Actions or a managed job), persist
versioned artifacts in durable storage, and have Streamlit read the latest successful
artifact bundle. Do not rely on page visits as the sole scheduler. A "Refresh now" button next to the status line
forces an immediate refresh.

**Limitations**

- Markets are close to efficient. A small, believable edge over a coin flip is a
  realistic outcome for a project like this; a large edge found in a backtest is
  usually overfitting or data leakage.
- Free RSS feeds only return recent headlines. Because the live app's storage resets
  whenever its container restarts, sentiment coverage reflects the latest refresh
  rather than weeks of accumulated history. Running the pipeline continuously (for
  example through the included GitHub Actions workflow) builds that longer history.
- Transaction costs, slippage and liquidity constraints are not modeled in the
  backtest.
- This is a research and portfolio artifact, not investment advice.
        """)


def render_footer():
    st.markdown(
        '<div class="footer-note">Built by Krish Gupta &middot; '
        '<a href="https://krishgupta.in">krishgupta.in</a></div>',
        unsafe_allow_html=True,
    )


def main():
    render_header()

    with st.spinner("Checking for fresh data. The first run after a restart can take a minute or two."):
        last_run_epoch, error_note = ensure_fresh_data()

    render_status_row(last_run_epoch, error_note)

    features_df = load_features(last_run_epoch)
    model = load_model(last_run_epoch)
    backtest_df = load_backtest(last_run_epoch)
    fold_metrics = load_fold_metrics(last_run_epoch)

    render_kpi_band(features_df, model, fold_metrics, backtest_df)

    pulse_tab, overview_tab, performance_tab, explorer_tab, methodology_tab = st.tabs(
        ["Market pulse", "Signals & ranking", "Performance lab", "Stock explorer", "Methodology"]
    )
    with pulse_tab:
        render_market_pulse(features_df)
    with overview_tab:
        render_top_picks(features_df, model)
    with performance_tab:
        render_backtest(backtest_df)
    with explorer_tab:
        render_stock_detail(features_df)
    with methodology_tab:
        render_methodology()
    render_footer()


if __name__ == "__main__":
    main()
