"""In LSEG CodeBook run %run prepare_apple.py, then %run aapl_earnings_options.py."""
from pathlib import Path
import numpy as np
import pandas as pd
import lseg.data as ld
from aapl_earnings_options import history

root = Path("private_earnings_pilot")
root.mkdir(exist_ok=True)
ld.open_session()
raw = ld.get_data("AAPL.O", fields=["TR.EPSActValue.periodenddate","TR.EPSActValue.announcedate",
    "TR.EPSActValue"], parameters={"SDate":"2020-01-01","EDate":"2026-03-31","Period":"FQ0","Frq":"FQ"})
cal = raw.rename(columns={"Period End Date":"quarter_end","Report Date":"announced",
                         "Earnings Per Share - Actual":"actual_eps"})[["quarter_end","announced","actual_eps"]].copy()
cal["quarter_end"] = pd.to_datetime(cal.quarter_end)
cal["announced"] = pd.to_datetime(cal.announced)
cal = cal[cal.announced.dt.year.between(2021,2025)].drop_duplicates().sort_values("announced")
if cal.quarter_end.isna().any() or cal.quarter_end.duplicated().any() or cal.announced.duplicated().any():
    raise ValueError("Check the fiscal-quarter and release keys")
if not cal.groupby(cal.announced.dt.year).size().reindex(range(2021,2026),fill_value=0).eq(4).all():
    raise ValueError("Expected four Apple releases per year")
cal.to_csv(root/"aapl_earnings_calendar_2021_2025.csv",index=False)
surprises, reactions = [], []
for event in cal.itertuples(index=False):
    day = event.announced.normalize()
    start, end = day-pd.Timedelta(days=18), day+pd.Timedelta(days=7)
    market = history("SPY.P", ["TRDPRC_1"], start,end)
    sessions = market.index[market.TRDPRC_1.gt(0)]
    prior, following = sessions[sessions<day],sessions[sessions>day]
    if day not in sessions or len(prior)<5 or following.empty:
        raise ValueError(f"Missing sessions around {day}")
    target = prior[-1]
    h = ld.get_data("AAPL.O",fields=["TR.EPSMean(Period=FQ1).periodenddate",
        "TR.EPSMean(Period=FQ1).calcdate","TR.EPSMean(Period=FQ1)"],
        parameters={"SDate":str((target-pd.Timedelta(days=7)).date()),"EDate":str(target.date()),"Frq":"D"})
    keep = (pd.to_datetime(h["Period End Date"]).dt.normalize().eq(event.quarter_end.normalize())
            & pd.to_datetime(h["Calc Date"]).dt.normalize().eq(target))
    estimates = pd.to_numeric(h.loc[keep,"Earnings Per Share - Mean"],errors="coerce").dropna().unique()
    if len(estimates)!=1 or not np.isfinite([event.actual_eps, estimates[0]]).all():
        raise ValueError(f"Ambiguous or missing EPS on {day}")
    surprise = float(event.actual_eps) - float(estimates[0])
    surprises.append(dict(release_date=day.date(),quarter_end=event.quarter_end.date(),
                          actual_eps=event.actual_eps,mean_eps=estimates[0],consensus_date=target.date(),
                          surprise_per_share=surprise,status="matched"))
    clock = event.announced.strftime("%H:%M:%S")
    if clock>"16:00:00":
        close_day,open_day=day,following[0]
    elif "00:00:00"<clock<"09:30:00":
        close_day,open_day=prior[-1],day
    else:
        raise ValueError(f"Review missing, intraday or boundary timing for {day}")
    s = history("AAPL.O",["OPEN_PRC","TRDPRC_1"],start,end,stock=True)
    scale,previous,opening=s.at[prior[-5],"TRDPRC_1"],s.at[close_day,"TRDPRC_1"],s.at[open_day,"OPEN_PRC"]
    if not np.isfinite([scale,previous,opening]).all() or min(scale,previous,opening)<=0:
        raise ValueError(f"Invalid stock prices around {day}")
    change = 100*np.log(opening/previous)
    reactions.append(dict(release_date=day.date(),surprise_per_share=surprise,scale_date=prior[-5].date(),
        scaled_surprise_pct=100*surprise/scale,overnight_log_return_pct=change,
        absolute_overnight_move_pct=abs(change),status="ok"))
    print(day.date(), "matched",flush=True)
pd.DataFrame(surprises).to_csv(root/"aapl_earnings_surprises_2021_2025.csv",index=False)
pd.DataFrame(reactions).to_csv(root/"aapl_earnings_reactions_2021_2025.csv",index=False)
print("Usable reactions:",len(reactions),"of",len(cal))
