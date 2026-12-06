# What option prices tell us about future volatility

**Suyog MC · December 2026**

I started with a trading question. Could a simple pricing rule pick Apple calls worth buying? The rule made money in a five-year backtest, but random selections with the same number of trades often did as well. I then tested a question I could measure more directly: how accurately did option prices anticipate the size of a stock’s moves over the following month?

## Findings

Across **1,765 stock-months for 30 U.S. stocks from 2021 to 2025**, midpoint implied volatility missed subsequent realized volatility by **5.78 annualized percentage points** on average. The closest historical benchmark used 60 daily stock returns through the entry close and missed by **6.90 points**. Giving each month equal weight, the improvement was **1.13 points**, with a 95% six-month block-bootstrap interval of **0.48 to 1.92**.

Shortening the model training window to 756 sessions improved GARCH and HAR. Rolling GARCH missed by **7.32 points**, and rolling log-HAR missed by **7.71**. The simpler 60-day benchmark remained the toughest comparison on mean absolute error.

The Apple rule bought **19 of 60** eligible calls and earned **$34.85 per share** cumulatively before costs. Of 100,000 random selections with the same trade count and hypothetical execution assumptions, **32.2%** matched or beat that result. The evidence for a volatility forecast was stronger than the evidence for a repeatable trading advantage.

## Method

Each month I compared the volatility implied by near-the-money call and put quotes with forecasts based on stock returns. I measured realized volatility from the trading session after entry through expiration, typically about a month. Every model was scored against the same outcomes. The resampling procedure keeps stocks together within each month to preserve common market shocks. The universe was selected retrospectively and some stock-months lacked usable quotes. Daily quotes also limit how precisely stock and option timestamps can be aligned.

## Try the code

Use Python 3.12 or later from the repository root:

    python -m pip install -r requirements.txt
    python analysis/demo.py

The demo generates a return series in memory, fits the historical models, and scores their forecasts against subsequent simulated returns. The empirical findings above come from a separate run using licensed inputs.

## Replicate with authorized inputs

Data sources for the original study were LSEG Workspace/CodeBook for options and stock histories, and CRSP accessed through Wharton Research Data Services (WRDS) for daily stock history. The repository contains code and full-sample findings. Market records, monthly summaries, trade logs and the private report are excluded.

To repeat the empirical analysis, use your own appropriately authorized study-compatible inputs. Work in a private directory. Set PROJECT to the absolute path of this repository, then run:

    python "$PROJECT/analysis/daily_models.py" panel_after_recovery.csv crsp_daily_panel.csv
    python "$PROJECT/analysis/rolling_check.py" panel_after_recovery.csv crsp_daily_panel.csv
    python "$PROJECT/analysis/random_selection_test.py"
    python "$PROJECT/analysis/summarize_private.py" rolling_benchmark_results.csv aapl_2021_2025_results.csv "$PROJECT/summaries"
    python "$PROJECT/reproduce_findings.py"

The panel file supplies symbol, observation date, expiry, validity status, 21-day historical volatility, midpoint implied volatility and realized volatility. The CRSP file supplies ticker, date and ex-distribution daily return. The Apple script reads the private monthly backtest file and reconstructs the buy decision and expiration payoff. The final script uses the locally generated summaries to calculate forecast rankings and the block-bootstrap interval. Starting from vendor databases also requires constructing comparable contracts and observations; the estimation scripts start from prepared inputs.
