# Dashboard: how to read it

This is an educational market-analysis project, not financial advice or a trade execution tool.

## Start here

1. **Market overview**: the broad picture for the latest dated data available.
   - Constituents covered: how many ticker rows exist for the latest date.
   - Advancers / decliners: count of stocks whose close rose / fell versus the prior available date.
   - Data completeness: proportion of key fields populated; missing values are not treated as zero.
2. **Stock rankings**: model-ordered stocks with an estimated probability of closing higher on the next trading session.
   - This probability is not the size of a predicted return and is not a guarantee.
   - RSI (14) is a momentum oscillator; traders commonly watch 30 and 70 as oversold/overbought reference levels, not universal signals.
   - MACD delta is the difference between MACD and its signal line; positive/negative values indicate relative momentum, not certainty.
   - Key drivers are model explanation hints, not causal explanations.
3. **Backtest results**: a historical simulation.
   - Strategy total return is the simulated strategy's cumulative return over the displayed period.
   - Nifty 50 total return is the benchmark over the same period.
   - Drawdown shows decline from a prior strategy peak.
   - Rolling Sharpe is a historical risk-adjusted metric and is unstable over short windows.
   - Historical results can overstate future performance; inspect out-of-sample fold metrics.
4. **Explore a stock**: historical closing price for one selected constituent.
5. **How it works**: data sources, features and limitations.

## What was removed

News/sentiment UI and its refresh-stage calls were removed because headline matching had zero reliable coverage. Sentiment is not used in the production ranking feature set. The project may retain historical sentiment artifacts or research modules, but the live dashboard does not display or depend on them.

## Refresh behavior

The app automatically refreshes after the configured cache period, and **Refresh now** clears the refresh cache. The first refresh after a deployment/restart may take longer. If refresh fails, the app may show previously saved data; check the displayed date and any refresh warning before interpreting it as current.
