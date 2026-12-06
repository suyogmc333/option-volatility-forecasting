"""Run beside aapl_2021_2025_results.csv, or paste into an LSEG CodeBook cell."""
import numpy as np
import pandas as pd

data = pd.read_csv("aapl_2021_2025_results.csv", parse_dates=["signal_date"])
data = data.sort_values("signal_date").reset_index(drop=True)
assert data.signal_date.dt.to_period("M").tolist() == list(pd.period_range("2021-01", "2025-12", freq="M"))
assert data[["strike", "expiry_close", "entry_ask", "bs_price", "signal_ask"]].notna().all().all()

# Reconstruct outcomes for every eligible month, including the skipped months.
payoff = (data.expiry_close - data.strike).clip(lower=0)
data["pnl_cents"] = np.rint(100 * (payoff - data.entry_ask)).astype("int64")
data["selected"] = data.bs_price > data.signal_ask
assert np.allclose(data.pnl_cents / 100, data.always_buy_pnl)
assert np.allclose(data.pnl_cents.where(data.selected, 0) / 100, data.original_pnl)

def benchmark(frame):
    pnl = frame.pnl_cents.to_numpy()
    k = int(frame.selected.sum())
    model = pnl[frame.selected.to_numpy()].sum()
    rng = np.random.Generator(np.random.PCG64(42))
    totals = []
    for _ in range(100):
        # The k smallest independent random ranks select k distinct months per row.
        ranks = rng.random((1000, len(pnl)))
        picks = np.argpartition(ranks, k - 1, axis=1)[:, :k]
        totals.append(pnl[picks].sum(axis=1))
    random_pnl = np.concatenate(totals)
    matches = int((random_pnl >= model).sum())
    print(f"{k} buys from {len(frame)} months")
    print(f"Model P&L per share: {model / 100:+.2f}")
    print(f"Median random P&L per share: {np.median(random_pnl) / 100:+.2f}")
    print(f"Matched or beat model: {matches:,}/{len(random_pnl):,} ({matches / len(random_pnl):.1%})")

print("Full sample")
benchmark(data)
print("\nExcluding June 2024 from both groups")
benchmark(data.loc[data.signal_date != pd.Timestamp("2024-06-03")])
