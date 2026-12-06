"""Recompute the Apple announcement results from the private CodeBook comparison."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def summarize(data):
    data = data.copy()
    days = pd.to_datetime(data.release_date, errors="raise")
    if days.isna().any() or days.dt.normalize().duplicated().any():
        raise ValueError("Expected one dated row per release")
    expected = {"ok", "negative variance", "review"}
    if not data.status.isin(expected).all():
        raise ValueError("Unknown or missing event status")
    good = data.loc[data.status.eq("ok")].copy()
    if good.empty:
        raise ValueError("No usable midpoint estimates")
    mid = good.event_variance.to_numpy(float)
    actual = good.actual_move_pct.to_numpy(float)
    if not np.isfinite([mid, actual]).all() or np.any(mid < 0) or np.any(actual < 0):
        raise ValueError("Invalid variance or absolute realized move")
    if not np.allclose(good.implied_move_pct, 100*np.sqrt(mid)):
        raise ValueError("Check percent and decimal units in option estimates")
    paired = good.dropna(subset=["lower_variance"])
    lower = paired.lower_variance.to_numpy(float)
    actual_sq = np.square(paired.actual_move_pct.to_numpy(float) / 100)
    if len(lower) < 2 or not np.isfinite(lower).all():
        raise ValueError("Need two or more finite lower-bound comparisons")
    # Negative component estimates remain signed. A negative mean has no real RMS.
    def rms(variances):
        mean = float(np.mean(variances))
        if mean < 0:
            raise ValueError("Negative aggregate variance; RMS is undefined")
        return 100*np.sqrt(mean)
    gaps = []
    for idx in range(len(lower)):
        gaps.append(rms(np.delete(lower,idx)) - rms(np.delete(actual_sq,idx)))
    return dict(candidates=len(data), usable=len(good), missing=int(data.status.eq("review").sum()),
                negative_mid_variance=int(data.status.eq("negative variance").sum()),
                mid_above=int(np.sum(100*np.sqrt(mid)>actual)), mid_rms_pct=rms(mid),
                actual_rms_pct=rms((actual/100)**2), lower_pairs=len(lower),
                negative_lower_variance=int(np.sum(lower<0)), lower_above=int(np.sum(lower>actual_sq)),
                lower_rms_pct=rms(lower), lower_actual_rms_pct=rms(actual_sq),
                lower_gap_pp=rms(lower)-rms(actual_sq), loo_min_pp=float(min(gaps)),
                loo_max_pp=float(max(gaps)), loo_positive=int(np.sum(np.array(gaps)>0)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("comparison", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--check", type=Path, help="Compare with reported aggregates to their published precision")
    args = p.parse_args()
    values = summarize(pd.read_csv(args.comparison))
    output = json.dumps(values, indent=2, allow_nan=False)
    print(output)
    if args.out:
        args.out.write_text(output + "\n")
    if args.check:
        reference = json.loads(args.check.read_text())
        differences = {k:(values[k], v) for k,v in reference.items()
                       if (round(values[k], 2) != round(v, 2) if isinstance(v, float) else values[k] != v)}
        if differences:
            raise SystemExit(f"Results differ from the published run: {differences}")
        print("All reported aggregates match at displayed precision.")
