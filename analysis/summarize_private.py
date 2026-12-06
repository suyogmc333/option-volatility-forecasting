"""Build monthly cross-stock summary statistics and a full-sample Apple benchmark locally."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

MODELS = ["mid_iv", "hv60_entry_close", "hv60", "garch", "garch_756",
          "hv", "har", "har_756", "loghar_756"]


def panel_summary(panel):
    month = pd.to_datetime(panel.date).dt.to_period("M")
    errors = 100 * panel[MODELS].sub(panel.realized, axis=0)
    if panel.assign(month=month).duplicated(["symbol","month"]).any() or not np.isfinite(errors).all().all():
        raise ValueError("The comparison requires unique and complete stock-months.")
    counts = errors.groupby(month).size()
    if len(counts) != 60 or counts.sum() != 1765:
        raise ValueError("Expected the complete study sample.")
    rows = []
    for model in MODELS:
        values = errors[model]
        rows.append(pd.DataFrame({"model":model,"n":counts,
                                  "bias_pp":values.groupby(month).mean(),
                                  "mae_pp":values.abs().groupby(month).mean(),
                                  "mse_pp2":values.pow(2).groupby(month).mean()}))
    return pd.concat(rows).rename_axis("month").reset_index()


def apple_summary(trades):
    # Restore chronological order to reproduce the seeded simulation.
    trades = trades.sort_values("signal_date")
    pnl = np.rint(100*((trades.expiry_close-trades.strike).clip(lower=0)-trades.entry_ask)).to_numpy(dtype=int)
    buy = (trades.bs_price > trades.signal_ask).to_numpy()
    k = int(buy.sum())
    observed = pnl[buy].sum()
    rng = np.random.default_rng(42)
    matches = 0
    for _ in range(100):
        ranks = rng.random((1000,len(trades)))
        draw = np.argpartition(ranks,k-1,axis=1)[:,:k]
        matches += int(np.count_nonzero(pnl[draw].sum(axis=1)>=observed))
    return pd.DataFrame([dict(eligible_months=len(trades),buys=k,
                              gross_pnl_per_share=observed/100,
                              randomizations=100000,matched_or_beat=matches)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rolling_forecasts", type=Path)
    parser.add_argument("apple_backtest", type=Path)
    parser.add_argument("outdir", type=Path)
    args = parser.parse_args()
    panel = panel_summary(pd.read_csv(args.rolling_forecasts))
    apple = apple_summary(pd.read_csv(args.apple_backtest))
    args.outdir.mkdir(parents=True, exist_ok=True)
    panel.to_csv(args.outdir/"monthly_panel.csv",index=False,float_format="%.12g")
    apple.to_csv(args.outdir/"apple_summary.csv",index=False)
