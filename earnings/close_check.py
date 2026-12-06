"""Rebuild both Apple event windows from the private CodeBook comparison and CRSP."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd


def paired_events(comparison,crsp):
    rows=comparison.loc[comparison.status.eq("ok")].copy()
    if rows.empty or rows.release_date.duplicated().any():
        raise ValueError("Expected one eligible option row per release")
    crsp=crsp.copy()
    crsp["date"]=pd.to_datetime(crsp.date)
    sessions=pd.DatetimeIndex(crsp.date.unique()).sort_values()
    stock=crsp.loc[crsp.ticker.eq("AAPL")].set_index("date").reindex(sessions)
    for idx,e in rows.iterrows():
        stamp=pd.Timestamp(e.announced)
        if stamp.tzinfo is not None:
            stamp=stamp.tz_convert("America/New_York").tz_localize(None)
        day=stamp.normalize()
        t=stamp.strftime("%H:%M:%S")
        if day!=pd.Timestamp(e.release_date).normalize() or day not in sessions:
            raise ValueError(f"Invalid release date {e.release_date}")
        i=sessions.get_loc(day)
        if t>"16:00:00" and i+1<len(sessions):
            a,b=sessions[i:i+2]
        elif "00:00:00"<t<"09:30:00" and i>0:
            a,b=sessions[i-1:i+1]
        else:
            raise ValueError(f"Review release timing {stamp}")
        before,after=stock.at[a,"spot"],stock.at[b,"spot"]
        if min(before,after)<=0 or not np.isclose(after/before,1+stock.at[b,"retx"],rtol=0,atol=.0002):
            raise ValueError(f"Missing close or price-basis discrepancy {day}")
        rows.loc[idx,"close_to_close_pct"]=100*np.log(after/before)
    rows["ticker"]="AAPL"
    rows["overnight_pct"]=rows.actual_move_pct
    return rows


if __name__=="__main__":
    from panel_ibes import aggregate
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("comparison",type=Path)
    p.add_argument("crsp",type=Path)
    args=p.parse_args()
    data=paired_events(pd.read_csv(args.comparison),pd.read_csv(args.crsp))
    table=aggregate(data)
    print(table[table["sample"].eq("both windows available")].round(4).to_string(index=False))
    for window in ["overnight_pct","close_to_close_pct"]:
        subset=data.loc[data.lower_variance.ge(0)].dropna(subset=[window])
        if len(subset)>1:
            gaps=[]
            for i in subset.index:
                other=subset.drop(i)
                gaps.append(100*np.sqrt(other.lower_variance.mean())-np.sqrt((other[window]**2).mean()))
            print(window,"lower gap omitting one release:",round(min(gaps),4),"to",round(max(gaps),4))
