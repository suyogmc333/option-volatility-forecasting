# What option prices tell us about future volatility

Suyog MC · December 2026

The main forecasting study has 1,765 usable stock-months. In a separate Apple earnings pilot, options implied a 4.41% RMS move across 17 releases. Realized RMS was 3.24% close-to-close and 3.21% overnight. The lower spread scenario gave 4.15%. The multi-issuer earnings extension requires a licensed run. No 30-stock earnings-group estimates are distributed.

## Start in LSEG CodeBook

1. Upload and extract this archive into CodeBook. Open **run_study.ipynb** in its extracted project folder.
2. In the first code cell set DATA to the folder containing your private **crsp_daily_panel.csv**, **panel_after_recovery.csv** and **daily_benchmark_results.csv**. Pick the New York reporting timezone for the vendor field or verify returned timestamps are timezone-aware. The historical Apple export displayed the October 30, 2025 release at 16:30 New York time. Date-only rows cannot be used for an event reaction.
3. Select **Run All Cells**. It performs an Apple check if your earlier comparison exists, fetches the calendar for the fixed 30 names, collects event windows and generates I/B/E/S-only monthly and event summaries. Each completed release is checkpointed. Rerun after an interruption. To refresh already processed rows after a vendor correction or transient data failure, set RETRY to True. The separate coverage table lists each issuer, including failed ones. Review coverage before interpreting any aggregate.
4. If you only want the new Apple comparison, run the setup and Apple cells. With the original licensed inputs this also computes the full-day counts and leave-one-out range. The code accepts the original comparison's actual_move_pct as the absolute overnight log return.

The CRSP export must contain each issuer's daily unadjusted spot, ex-dividend return (retx) and date, plus warmup sessions. The monthly option panel and benchmark files are only needed for the monthly split. The notebook reports calendars with fewer than 20 returns for review. A typical five-year universe has roughly 600 quarterly releases before timing, quote and spread filters. The sample size is an output. Missing event rows, negative event variance, missing consensus and missing opening prices are distinguishable in private_ibes_study. The monthly classifications require adjacent fiscal quarters and exclude date-boundary cases from the primary results. Surprise is absolute actual EPS less the last pre-release session’s consensus, scaled by the price five sessions earlier. Forecasts and actual EPS must be on the same share basis. At known restatements or split-basis differences, review the vendor history before using the surprise sort.

## Design and files

* **earnings/panel_ibes.py** collects fiscal quarters, actual EPS and consensus using LSEG estimates fields, and applies the Apple two-expiry design to each issuer. Options and returns use daily data. Quote date and expiries are consecutive Friday-ending exchange weeks. Contract selection uses the nearest eligible common strike, on the same $2.50 grid within 1% of spot, and positive two-sided quotes within a 25% spread. A high strike requires matching vendor terms. The 4% rate and parity checks match the pilot. Quarter-specific RICs, delistings and adjusted contracts can limit coverage. No historical schedule of trader expectations is inferred from the actual report dates. Handle ambiguous timestamps and nonstandard trading sessions as review cases.
* **earnings/close_check.py** recomputes stock close-to-close log returns for the exact private Apple option cohort. A post-close report uses the day’s close and following session’s close. A pre-open report uses the previous close and report-day close. CRSP returns provide an independent price-basis check. The event runner also measures the first regular-session open after the news.
* **earnings/monthly.py** compares midpoint versus 60-day forecasts with absolute and absolute log losses. It uses issuer and entry-month fixed effects, and month-level score sums with five Bartlett lags. Four previous surprises measure uncertainty. **earnings/plot_log.py** can render fresh monthly output.
* **earnings/prepare_apple.py**, **earnings/aapl_earnings_options.py** and **earnings/summarize.py** reproduce the original Apple pilot in CodeBook. Run the first two in sequence from a private directory with their modules on the import path. The Apple pilot used the 20 LSEG I/B/E/S releases in 2021–2025. Missing paired quotes were recorded on January 27, 2021, October 27, 2022 and February 2, 2023. **earnings/figures.py** redraws the Apple RMS comparison from reported aggregate values. Displaying the chart does not rerun the underlying study.

Option event variance equals back-expiry total variance minus front-expiry total variance multiplied by back/front time to maturity. The lower scenario uses front asks and back bids. Both the overnight and full-day returns are noisy outcomes for that estimate, which assumes constant ordinary variance across expiries. Aggregates take the square root of the average variance or squared log return. “Above” compares each estimate with the magnitude of its realized move. RMS gaps and paired counts use common rows for the relevant comparison. An RMS comparison does not measure realized strategy profit.

## Earlier trading and forecasting analyses

Run these from a **private working directory** using absolute paths to the scripts or with PROJECT set to the absolute extracted package directory. The market-wide preprocessing starts from the private recovered option panel. The Apple trading benchmark starts from the original private monthly backtest. An LSEG entitlement alone does not reconstruct the selected vendor records, quote filters or security histories.

    python "$PROJECT/parent/daily_models.py" panel_after_recovery.csv crsp_daily_panel.csv
    python "$PROJECT/parent/rolling_check.py" panel_after_recovery.csv crsp_daily_panel.csv
    python "$PROJECT/parent/score_rolling.py"
    python "$PROJECT/parent/random_selection_test.py"
    python "$PROJECT/parent/summarize_private.py" rolling_benchmark_results.csv aapl_2021_2025_results.csv "$PROJECT/parent/summaries"
    python "$PROJECT/parent/reproduce_findings.py"

Input schemas: the panel includes symbol, date, expiry, status, hv, mid_iv and realized. The CRSP daily file supplies ticker, date and retx with history from 2018 and complete exchange sessions for the forecast horizon. The LSEG panel carries the verified expiry dates. Historical and implied volatilities are annualized decimals. The monthly Apple file includes signal_date, strike, expiry_close, entry_ask, signal_ask, bs_price, buy, original_pnl and always_buy_pnl. The WRDS acquisition helper is parent/export_crsp_daily.py. Generated monthly summaries in parent/summaries stay private.

For the original report graphics run **python "$PROJECT/parent/make_figures.py"** in the private directory after producing both benchmark-result files. It additionally reads aapl_2026_first_option_test.csv, apple_january_closes.csv and aapl_daily_equity_and_drawdowns.csv alongside aapl_2021_2025_results.csv. It generates the January pricing simulation, equity paths, random-selection and block-bootstrap figures, benchmark ranking and two vector heatmaps using the original study schemas. Rebuilding these older graphics requires those licensed inputs. The 2026 examples are retrospective execution illustrations.

### Building the parent input files from vendor histories

The parent/collect folder contains the original Apple export notebooks. Copy them into your private working folder. Run export_monthly.ipynb, export_daily_bids.ipynb and backtest.ipynb in that order. Supply your local FRED DGS1MO series as rates.csv (date, percent) and the Apple dividend history as dividends.csv (declared, ex_date, payment, amount). The rate series must include the prior trading session used on each signal date. These notebooks produce the private backtest and equity files used above.

To rebuild the monthly panel, copy parent/collect/panel.py, audit.py and recover_quotes.py into that same private working folder with rates.csv. In CodeBook run **%run panel.py**, followed by **%run recover_quotes.py panel_checkpoint.csv crsp_daily_panel.csv**. The scripts apply the original 30-symbol universe and contract conventions. Recovery uses date-matched CRSP stock data and LSEG option histories for Walmart and BlackRock. Check 1,765 usable rows, including 58 Walmart and 31 BlackRock, against the archived study. Identifier history and entitlements affect coverage; investigate mismatches before comparing scores. The licensed inputs and the original study's frozen rows are omitted from this archive.

## Try without licensed data

    python -m pip install -r requirements.txt
    cd parent && python demo.py

The demo generates a return series in memory, fits the historical models and scores their forecasts against simulated returns.
