"""Compare historical and implied volatility around quarterly earnings. Inputs stay local."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t


def read_panel(folder, loss):
    keys = ["symbol", "date"]
    bench = pd.read_csv(folder / "daily_benchmark_results.csv", parse_dates=["date"])
    quotes = pd.read_csv(folder / "panel_after_recovery.csv", parse_dates=["date", "expiry"])
    good = quotes.loc[quotes.status.eq("ok"), keys + ["expiry"]]
    data = bench.merge(good, on=keys, how="outer", indicator=True, validate="one_to_one")
    if not data["_merge"].eq("both").all():
        raise ValueError("Benchmark rows and usable option windows disagree.")
    fields = ["mid_iv", "realized", "hv60_entry_close"]
    if not np.isfinite(data[fields]).all().all() or not data.expiry.gt(data.date).all():
        raise ValueError("Invalid forecast, outcome, or horizon.")
    data["ticker"] = data.symbol.str.split(".").str[0]
    data["month"] = data.date.dt.to_period("M")
    if data.duplicated(["ticker", "month"]).any():
        raise ValueError("Expected one window per issuer and entry month.")
    if loss == "log":
        if (data[fields] <= 0).any().any():
            raise ValueError("Log loss requires strictly positive observed and forecast volatility.")
        data["iv_error"] = np.log(data.mid_iv / data.realized).abs()
        data["hv_error"] = np.log(data.hv60_entry_close / data.realized).abs()
    else:
        data["iv_error"] = 100 * (data.mid_iv - data.realized).abs()
        data["hv_error"] = 100 * (data.hv60_entry_close - data.realized).abs()
    data["edge"] = data.hv_error - data.iv_error
    return data


def label(data, events, source):
    events = events.copy().sort_values(["ticker", "announced"])
    if events[["announced", "quarter_end", "ticker"]].isna().any().any():
        raise ValueError("Missing event key.")
    if any(events.duplicated(["ticker", col]).any() for col in ["announced", "quarter_end"]):
        raise ValueError("Duplicate announcement or fiscal quarter.")
    if source != "ibes" or "source" not in events or not events.source.eq("LSEG I/B/E/S").all():
        raise ValueError("Expected the quarterly I/B/E/S calendar from panel_ibes.py")
    # Export instructions require the pre-release consensus and a common share basis.
    snapshot = pd.to_datetime(events.consensus_asof, errors="raise")
    price_date = pd.to_datetime(events.price_date, errors="raise")
    used = events[["actual","estimate","price_before"]].notna().all(axis=1)
    if not ((snapshot < events.announced) & (price_date < events.announced)
            & (events.price_before > 0) & (price_date >= events.announced - pd.Timedelta(days=14)))[used].all():
        raise ValueError("Check pre-release consensus date and price scale.")
    events["surprise"] = ((events.actual - events.estimate) / events.price_before).abs().where(used)
    groups = dict(tuple(events.groupby("ticker")))
    labels = []
    for row in data.itertuples():
        history = groups.get(row.ticker, events.iloc[:0])
        before = history[history.announced < row.date]
        after = history[history.announced > row.expiry]
        inner = history[(history.announced > row.date) & (history.announced < row.expiry)]
        boundary = history.announced.isin([row.date, row.expiry]).any()
        # Require a bracketing calendar and consecutive fiscal quarters. Missing history is unknown.
        chain = history.iloc[0:0]
        if len(before) and len(after):
            chain = history[history.announced.between(before.announced.iloc[-1], after.announced.iloc[0])]
        covered = len(chain) >= 2 and chain.quarter_end.diff().dt.days.iloc[1:].between(70, 110).all()
        past = before.tail(4)
        usable_past = (len(past) == 4 and past.surprise.notna().all()
                       and past.quarter_end.diff().dt.days.iloc[1:].between(70, 110).all()
                       and (row.date - past.announced.iloc[-1]).days <= 135)
        labels.append((covered, bool(len(inner)), bool(boundary), past.surprise.mean() if usable_past else np.nan))
    out = data.copy()
    out[["covered", "interior", "boundary", "score"]] = pd.DataFrame(labels, index=data.index)
    median = out.groupby("month").score.transform("median")
    out["high"] = (out.score > median).astype(float).where(out.score.notna())
    return out


def fit(frame, interaction=False, lags=5):
    """OLS issuer and entry-month effects. Bartlett HAC on calendar-month score sums."""
    cols = ["event"]
    d = frame.copy()
    if interaction:
        d = d.dropna(subset=["high"]).copy()
        d["event_high"] = d.event * d.high
        cols += ["high", "event_high"]
    fixed = pd.get_dummies(d[["ticker", "month"]].astype(str), drop_first=True, dtype=float)
    X = np.column_stack([np.ones(len(d)), d[cols].astype(float), fixed])
    y = d.edge.to_numpy()
    beta, _, rank, _ = np.linalg.lstsq(X, y, rcond=None)
    if rank != X.shape[1]:
        raise ValueError("Insufficient variation to identify all effects.")
    resid = y - X @ beta
    months = pd.period_range(d.month.min(), d.month.max(), freq="M")
    scores = pd.DataFrame(X * resid[:, None]).groupby(d.month.to_numpy()).sum().reindex(months, fill_value=0).to_numpy()
    meat = scores.T @ scores
    for lag in range(1, min(lags + 1, len(scores))):
        lag_cov = scores[lag:].T @ scores[:-lag]
        meat += (1 - lag / (lags + 1)) * (lag_cov + lag_cov.T)
    bread = np.linalg.inv(X.T @ X)
    cov = bread @ meat @ bread
    # Degrees-of-freedom correction; t critical value uses the number of observed entry months.
    nmonths = d.month.nunique()
    cov *= nmonths / (nmonths - 1) * (len(d) - 1) / (len(d) - rank)
    contrasts = {"earnings minus other": {"event": 1}}
    if interaction:
        contrasts = {"high minus low during earnings": {"high": 1, "event_high": 1},
                     "extra earnings effect for high surprise": {"event_high": 1}}
    rows = []
    for name, weights in contrasts.items():
        c = np.zeros(len(beta))
        for col, weight in weights.items():
            c[cols.index(col) + 1] = weight
        estimate = float(c @ beta)
        half = t.ppf(.975, nmonths - 1) * np.sqrt(max(0, float(c @ cov @ c)))
        rows.append(dict(comparison=name, estimate=estimate, lower=estimate-half,
                         upper=estimate+half, observations=len(d), months=nmonths))
    return rows


def run(folder, event_path, dest, loss, source):
    d = label(read_panel(folder, loss), pd.read_csv(event_path, parse_dates=["announced", "quarter_end"]), source)
    dest.mkdir(parents=True, exist_ok=True)
    print("Windows, calendar-covered, ambiguous boundary only:",
          len(d), d.covered.sum(), (d.covered & d.boundary & ~d.interior).sum())
    rows = []
    for policy in ["exclude boundary", "include boundary", "outside boundary"]:
        sample = d[d.covered].copy()
        if policy == "exclude boundary":
            sample = sample[~sample.boundary | sample.interior].copy()
        sample["event"] = (sample.interior | (sample.boundary & (policy == "include boundary"))).astype(int)
        for interaction in [False, True]:
            for result in fit(sample, interaction):
                rows.append(dict(policy=policy, **result))
        if policy == "exclude boundary":
            for groups, filename in [(["event"], "by_event"), (["event", "high"], "by_event_and_surprise")]:
                table = sample.groupby(groups).agg(windows=("edge", "size"), issuers=("ticker", "nunique"),
                        mean_realized_vol=("realized", "mean"), iv_mae=("iv_error", "mean"), hv60_mae=("hv_error", "mean"), advantage=("edge", "mean"))
                table.to_csv(dest / (filename + ".csv"))
                print(table.round(3))
    results = pd.DataFrame(rows)
    results.to_csv(dest / "comparisons.csv", index=False)
    print(results.round(3).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, required=True, help="Private benchmark and option-panel folder")
    parser.add_argument("--events", type=Path, required=True, help="Private quarterly event CSV")
    parser.add_argument("--out", type=Path, default=Path("aggregates"))
    parser.add_argument("--loss", choices=["log", "absolute"], default="log")
    parser.add_argument("--source", choices=["ibes"], default="ibes")
    args = parser.parse_args()
    run(args.folder, args.events, args.out / args.source / args.loss, args.loss, args.source)
