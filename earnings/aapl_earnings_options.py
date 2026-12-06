"""Run in LSEG CodeBook after building the Apple release calendar and reactions."""
from pathlib import Path
import math

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import ndtr

ROOT = Path("private_earnings_pilot")
OUT = ROOT / "apple_daily_options_v1"
RATE = 0.04  # Fixed assumption to reproduce the October pilot.


def history(ric, fields, start, end, stock=False):
    import lseg.data as ld
    options = {"adjustments": ["unadjusted"]} if stock else {}
    data = ld.get_history(universe=ric, fields=fields, interval="1D",
                          start=str(start.date()), end=str(end.date()), **options)
    if data is None or data.empty:
        raise ValueError("No daily history for " + ric)
    if isinstance(data.columns, pd.MultiIndex):
        columns = {}
        for f in fields:
            hits = [c for c in data.columns if f in c]
            if len(hits) != 1:
                raise ValueError(f"{ric}: ambiguous field {f}")
            columns[f] = data[hits[0]]
        data = pd.DataFrame(columns)
    data = data[fields].apply(pd.to_numeric, errors="coerce").astype(float)
    data.index = pd.to_datetime(data.index, utc=True).tz_convert(None).normalize()
    if data.index.has_duplicates:
        raise ValueError("Duplicate daily observations for " + ric)
    return data.sort_index()


def dates(stamp, trading_days):
    day = stamp.normalize()
    if day not in trading_days or stamp.hour == 0:
        raise ValueError("Unknown release time or missing release session")
    clock = (stamp.hour, stamp.minute, stamp.second)
    if not (clock < (9,30,0) or clock > (16,0,0)):
        raise ValueError("Review intraday or boundary release")
    # Last session of each Friday-ending week handles market holidays.
    weeks = pd.Series(trading_days, index=trading_days).groupby(trading_days.to_period("W-FRI")).max()
    if clock < (9,30,0):
        previous = weeks[weeks < day]
        following = weeks[weeks >= day]
    else:
        previous = weeks[weeks <= day]
        following = weeks[weeks > day]
    if len(previous) < 2 or following.empty:
        raise ValueError("Calendar does not bracket release")
    quote, front, back = previous.iloc[-2], previous.iloc[-1], following.iloc[0]
    if not (5 <= (front-quote).days <= 9 and 5 <= (back-front).days <= 9):
        raise ValueError("Unexpected spacing of weekly dates")
    return quote, front, back


def ric_for(k, expiry, is_put):
    months = "MNOPQRSTUVWX" if is_put else "ABCDEFGHIJKL"
    letter = months[expiry.month-1]
    suffix = "ABCDEFGHIJKL"[expiry.month-1]
    return f"AAPL{letter}{expiry:%d%y}{int(round(100*k)):05d}.U^{suffix}{expiry:%y}"


def pair(day, exp, k, audit):
    values = []
    for put in [False, True]:
        ric = ric_for(k, exp, put)
        q = history(ric, ["BID","ASK"], day-pd.Timedelta(days=2), day+pd.Timedelta(days=2))
        bid, ask = q.loc[day, ["BID","ASK"]]
        mid = (bid + ask) / 2
        if not np.isfinite([bid, ask]).all() or not 0 < bid <= ask or (ask-bid) > .25*mid:
            raise ValueError("Invalid or wide quote for " + ric)
        audit.extend([dict(ric=ric, date=day.date(), bid=bid, ask=ask)])
        values.append({"bid":bid, "mid":mid, "ask":ask})
    return values


def variance(quotes, side, k, spot, t):
    call, put = (leg[side] for leg in quotes)
    disc = math.exp(-RATE*t)
    forward = k + (call-put)/disc
    if not .975 <= forward/spot <= 1.025 or not disc*max(forward-k,0) < call < disc*forward:
        raise ValueError("Parity or call bounds failed")
    def residual(w):
        d1 = math.log(forward/k)/w + .5*w
        return disc*(forward*ndtr(d1)-k*ndtr(d1-w))-call
    return brentq(residual, 1e-8, 10.)**2


def estimate(event, row, audit):
    day = event.announced.normalize()
    spy = history("SPY.P", ["TRDPRC_1"],day-pd.Timedelta(days=30),day+pd.Timedelta(days=15))
    quote, front, back = dates(event.announced, spy.index[spy.TRDPRC_1.gt(0)])
    row.update(quote_date=quote.date(), front=front.date(), back=back.date())
    spot = history("AAPL.O", ["TRDPRC_1"],quote-pd.Timedelta(days=2),quote+pd.Timedelta(days=2),True).loc[quote,"TRDPRC_1"]
    if not np.isfinite(spot) or not 0 < spot < 990:
        raise ValueError("No valid spot in supported strike range")
    # Search the pilot's $2.50 grid, nearest first, within 1% of spot.
    strikes = [2.5*i for i in range(math.ceil(.99*spot/2.5), math.floor(1.01*spot/2.5)+1)]
    tf, tb = (front-quote).days/365., (back-quote).days/365.
    failures = []
    for k in sorted(strikes, key=lambda k:(abs(k-spot),k)):
        try:
            f, b = pair(quote, front, k, audit), pair(quote, back, k, audit)
            def jump(short_side, long_side):
                return variance(b,long_side,k,spot,tb) - variance(f,short_side,k,spot,tf)*tb/tf
            j = jump("mid","mid")
        except Exception as exc:
            failures.append(f"{k}: {exc}")
            continue
        row.update(strike=k, spot=spot, event_variance=j, status="ok" if j >= 0 else "negative variance",
                   implied_move_pct=100*math.sqrt(j) if j >= 0 else np.nan)
        for name, short_side, long_side in [("lower","ask","bid"),("upper","bid","ask")]:
            try:
                bound = jump(short_side,long_side)
                row[name+"_variance"] = bound
                row[name+"_move_pct"] = 100*math.sqrt(bound) if bound >= 0 else np.nan
            except ValueError as exc:
                row[name+"_issue"] = str(exc)
        return
    raise ValueError(" | ".join(failures) or "No strike on grid within 1%")


def save(frame,path):
    temp = path.with_suffix(".tmp")
    frame.to_csv(temp,index=False)
    temp.replace(path)


def run():
    import lseg.data as ld
    ld.open_session()
    cal = pd.read_csv(ROOT/"aapl_earnings_calendar_2021_2025.csv",parse_dates=["announced"])
    cal["release_date"] = cal.announced.dt.strftime("%Y-%m-%d")
    reactions = pd.read_csv(ROOT/"aapl_earnings_reactions_2021_2025.csv")
    events = cal.merge(reactions,on="release_date",how="outer",validate="one_to_one",indicator=True)
    if len(events)!=20 or not events._merge.eq("both").all() or not events.status.eq("ok").all():
        raise ValueError("Expected the 20 matched, usable release reactions from the previous cell")
    OUT.mkdir(exist_ok=True)
    rows = []
    for e in events.sort_values("release_date").itertuples(index=False):
        path = OUT/(e.release_date+".csv")
        row = dict(release_date=e.release_date, announced=str(e.announced),
                   actual_move_pct=e.absolute_overnight_move_pct)
        cached = pd.read_csv(path) if path.exists() else pd.DataFrame()
        if (len(cached)==1 and cached.status.iloc[0] in ["ok","negative variance"]
                and cached.announced.iloc[0]==row["announced"]
                and np.isclose(cached.actual_move_pct.iloc[0],row["actual_move_pct"])):
            row = cached.iloc[0].to_dict()
        else:
            audit = []
            try:
                estimate(e,row,audit)
            except Exception as exc:
                row.update(status="review", reason=f"{type(exc).__name__}: {exc}")
            save(pd.DataFrame(audit,columns=["ric","date","bid","ask"]),OUT/(e.release_date+"_quotes.csv"))
            save(pd.DataFrame([row]),path)
        rows.append(row)
        print(e.release_date, row["status"], flush=True)
    table = pd.DataFrame(rows)
    save(table,OUT/"comparison.csv")
    ok = table.status.eq("ok")
    print(f"Usable option estimates: {ok.sum()} of {len(table)}")
    print("Negative variance:", table.status.eq("negative variance").sum())
    if ok.any():
        good = table[ok]
        print("Implied move above actual:", int((good.implied_move_pct>good.actual_move_pct).sum()), "of", len(good))
        # Compare second moments because sqrt(event variance) measures an RMS move.
        print("Implied RMS / realized RMS (%):",
              round(100*math.sqrt(good.event_variance.mean()),2),
              "/", round(math.sqrt((good.actual_move_pct**2).mean()),2))
    octrow = table[table.release_date.eq("2025-10-30")].iloc[0]
    print("October 2025 check:", octrow.status, "| implied",round(octrow.get("implied_move_pct",np.nan),2),
          "% | actual",round(octrow.actual_move_pct,2),"%")
    if table.status.eq("review").any():
        print(table.loc[table.status.eq("review"),["release_date","reason"]].to_string(index=False))
    print("Private results:",OUT/"comparison.csv")


if __name__ == "__main__":
    run()
