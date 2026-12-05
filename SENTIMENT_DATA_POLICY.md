# Historical news data and point-in-time policy

## Current limitations
The project consumes live/current RSS feed snapshots. RSS is not a complete historical archive. It cannot establish historical headline coverage or reproduce what was known at a past decision timestamp. Company aliases are useful for candidate tagging but cannot disambiguate every issuer mention.

## Production behavior
The primary classifier defaults to technical/fundamental features only. Sentiment columns remain in the feature table for diagnostic/ablation use, but are excluded from the live model feature set unless a developer explicitly opts into a research feature list.

`src/news_fetch.py` retains original publication text and computes `available_date` using Asia/Kolkata session cutoff (15:30) plus weekend roll-forward. This is an availability proxy and does not account for NSE holidays. A holiday-aware exchange calendar and intraday timestamp are required for a production point-in-time store.

## Historical data architecture recommended
1. Acquire a licensed historical news source with immutable article IDs, published/updated timestamps, source, canonical URL, full text, and vendor delivery/availability timestamp.
2. Resolve company entities using vendor identifiers (ISIN/LEI/NSE symbol) plus contextual disambiguation. Reject ambiguous matches rather than attaching them to multiple issuers.
3. Store raw articles append-only; hash canonical content; preserve revisions and first-seen timestamps.
4. Compute sentiment once per article, retaining model version, probabilities, confidence, text hash, and inference timestamp.
5. Aggregate per issuer and NSE session only from articles actually available before the chosen cutoff. Avoid assigning after-close headlines to same-session close-to-close prediction.
6. Audit coverage and false-positive entity links per symbol/month; report missing coverage explicitly, not as a neutral zero.
7. Validate with purged/embargoed chronological folds, realistic next-session execution, turnover-based costs, benchmarks, and sentiment-on/off paired tests.

No historical archive is synthesized from current RSS data. Until validated data exists, sentiment is excluded from primary production rankings.

## Provider option researched
Alpha Vantage documents NEWS_SENTIMENT with time_from/time_to filters, ticker filtering and up to 1000 records per request; its current documentation marks this endpoint Premium. Verify NSE ticker coverage, historical retention, quotas and licensing with your account. A ticker relevance score is not an immutable issuer identifier. Source: https://www.alphavantage.co/documentation/
