"""Print the forecast comparison from the bundled results. Run python check_benchmarks.py."""
from pathlib import Path
import numpy as np
import pandas as pd
from robustness import dm

data = pd.read_csv(Path(__file__).with_name("daily_benchmark_results.csv"), parse_dates=["date"])
models = ["mid_iv", "hv60_entry_close", "hv60", "garch", "hv", "har"]
month = data.date.dt.to_period("M")
if data.assign(month=month).duplicated(["symbol", "month"]).any():
    raise ValueError("Duplicate stock-month in comparison file")
if not np.isfinite(data[models + ["realized"]]).all().all():
    raise ValueError("A common outcome and all six forecasts are required for each row")
errors = data[models].sub(data.realized, axis="index").abs() * 100
summary = []
for model in models:
    gap = (errors[model] - errors.mid_iv).groupby(month).mean()
    p = np.nan if model == "mid_iv" else dm(data, model, "mid_iv", power=1)[3]
    summary.append((model, errors[model].mean(), gap.mean(), p))
print(f"{len(data):,} stock-months, {data.symbol.nunique()} stocks, {month.nunique()} months")
print(pd.DataFrame(summary, columns=["model", "pooled_MAE_pp", "equal_month_gap_pp", "paired_p"]).to_string(index=False))
