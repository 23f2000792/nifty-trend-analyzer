# Cross-sectional relative-performance track

Run after the feature pipeline: `py -m src.cross_sectional`

It learns next-session return relative to the same date's universe median, then ranks tickers daily. Walk-forward outputs include rank IC (Spearman score/realized return), top-N gross returns, a fixed-cost sensitivity net return, and equal-weight universe comparison.

Artifacts:
- `models/rank_oof_predictions.csv`
- `models/rank_daily_portfolio.csv`
- `models/rank_summary.json`
- `models/cross_sectional_ranker.pkl`

Interpretation and caveats:
- This is a research track, not evidence of a profitable edge.
- The feature timestamp cutoff must be verified: if features include same-day close/news not available before decision time, shift execution to the next tradable session.
- Fixed 10 bps daily haircut is only a sensitivity approximation, not turnover-aware costs.
- Benchmark/universe returns are equal-weighted across available names, not official Nifty 50.
- Evaluate multiple cost assumptions and compare against random/top momentum and equal-weight baselines.
- Target is same-date cross-sectional median-relative next-day return; this is a ranking target, not absolute price prediction.
