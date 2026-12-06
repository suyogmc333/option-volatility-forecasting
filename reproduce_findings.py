"""Run the aggregate-only replication from the repository root."""
from pathlib import Path
import numpy as np
import pandas as pd

import sys

source = Path(__file__).resolve().parent / "summaries"
needed = [source / "monthly_panel.csv", source / "apple_summary.csv"]
if not all(f.exists() for f in needed):
    sys.exit("Summary files not found in summaries/. Run the summarize step first; see README.")
panel = pd.read_csv(source / "monthly_panel.csv")
if panel.duplicated(["month","model"]).any():
    raise ValueError("Repeated monthly model summary")
counts = panel.pivot(index="month", columns="model", values="n")
if counts.isna().any().any() or not counts.eq(counts.iloc[:,0],axis=0).all().all():
    raise ValueError("Model samples differ")
print(f"{int(counts.iloc[:,0].sum()):,} stock-months over {len(counts)} months")
scores = []
for model, rows in panel.groupby("model"):
    scores.append({
        "model":model, "bias_pp":np.average(rows.bias_pp,weights=rows.n),
        "MAE_pp":np.average(rows.mae_pp,weights=rows.n),
        "RMSE_pp":np.sqrt(np.average(rows.mse_pp2,weights=rows.n)),
    })
print(pd.DataFrame(scores).set_index("model").sort_values("MAE_pp").round(4))
monthly = panel.pivot(index="month",columns="model",values="mae_pp").sort_index()
gap = (monthly.hv60_entry_close - monthly.mid_iv).to_numpy()
n = len(gap)
starts = np.random.default_rng(42).integers(n,size=(20_000,(n+5)//6,1))
indices = ((starts+np.arange(6))%n).reshape(20_000,-1)[:,:n]
low,high = np.quantile(gap[indices].mean(axis=1), [.025,.975])
print(f"Equal-month IV advantage: {gap.mean():.4f} pp; 95% bootstrap interval [{low:.4f}, {high:.4f}] pp")
a = pd.read_csv(source / "apple_summary.csv").iloc[0]
print(f"Apple private-run summary: {a.buys:.0f} buys, gross P&L ${a.gross_pnl_per_share:.2f}/share.")
print(f"Random selections matching or beating the rule: {a.matched_or_beat:.0f}/{a.randomizations:.0f} = {a.matched_or_beat/a.randomizations:.3%}")
