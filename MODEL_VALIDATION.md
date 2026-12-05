# Model validation protocol

## What is evaluated
- Expanding chronological walk-forward folds, with a one-date embargo before each test block.
- Fold metrics and pooled out-of-fold (OOF) probabilities: ROC-AUC, PR-AUC, balanced accuracy, precision, recall, F1, log-loss and Brier score.
- Feature ablation compares identical folds and estimator settings with technical/fundamental features only versus the same set plus sentiment.
- OOF rows are saved to `models/oof_predictions.csv`; summary metrics to `models/oof_summary.json`; ablation to `models/sentiment_ablation.csv`.

## Interpretation
A sentiment improvement is credible only if it is consistent across folds and improves more than one metric (especially OOF log-loss/Brier and cross-sectional portfolio outcomes), not merely accuracy. The baseline is a no-skill prevalence predictor and should be included in analysis. Avoid tuning against the test folds.

## Important caveats
- FinBERT is a text classifier, not a calibrated stock-return forecaster.
- Current target is next trading day's close-to-close positive return. It is intrinsically noisy.
- News feed coverage is incomplete and company-name matching remains a weak entity-resolution method. Verify links, source timestamp, company attribution and event relevance.
- Current dataset does not have intraday availability timestamps, so publication-date alignment alone cannot guarantee the article was available before the market close. For rigorous market prediction, features must be lagged to the next eligible trading session or use timestamp-aware cutoffs.
- Cross-sectional rows share market-wide shocks. Confidence intervals should be bootstrapped by trading date, not by individual ticker rows.
- Do not deploy claims of predictive edge without a robust holdout, transaction costs, slippage, and benchmark-relative portfolio simulation.
