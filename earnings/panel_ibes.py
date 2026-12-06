"""Run from CodeBook with run_study.ipynb. Private inputs and checkpoints stay local."""
from pathlib import Path
import math
import numpy as np
import pandas as pd

from aapl_earnings_options import dates, history, save, variance

SYMBOLS = """AAPL.O MSFT.O JPM.N UNH.N JNJ.N V.N PG.N HD.N MRK.N KO.N PEP.O WMT.N
MCD.N CSCO.O IBM.N CAT.N GS.N HON.O AXP.N NKE.N DIS.N BA.N CVX.N XOM.N ABT.N TGT.N
UPS.N LOW.N BLK.N LMT.N""".split()
KEYS = ["quarter_end", "timestamp", "actual"]
PRIVATE = Path("private_ibes_study")
def ids(symbol):
    return [symbol] if symbol != "WMT.N" else ["WMT.O", "WMT.N", "WMT.N^L25"]

def ny_stamp(value):
    t = pd.Timestamp(value)
    return t if t.tzinfo is None else t.tz_convert("America/New_York").tz_localize(None)

def calendar(symbol):
    import lseg.data as ld
    frames, reasons = [], []
    for ric in ids(symbol):
        try:
            df = ld.get_data(ric, fields=["TR.EPSActValue.periodenddate", "TR.EPSActValue.announcedate",
                "TR.EPSActValue"], parameters={"SDate":"2019-01-01","EDate":"2026-06-30","Period":"FQ0","Frq":"FQ"})
            part = df[["Period End Date","Report Date","Earnings Per Share - Actual"]].copy()
            part.columns = KEYS
            part = part.dropna(subset=["quarter_end","timestamp"])
            part["timestamp"] = part.timestamp.map(ny_stamp)
            part["quarter_end"] = pd.to_datetime(part.quarter_end).dt.normalize()
            part["actual"] = pd.to_numeric(part.actual, errors="coerce")
            frames.append(part)
        except Exception as exc:
            reasons.append(f"{ric}: {exc}")
    if not frames or all(x.empty for x in frames):
        raise ValueError("No quarterly I/B/E/S records. " + " | ".join(reasons))
    result = pd.concat(frames).drop_duplicates().sort_values("timestamp")
    if result.quarter_end.duplicated().any() or result.timestamp.dt.normalize().duplicated().any():
        raise ValueError("Conflicting quarterly dates or EPS. Review instrument history.")
    result["announced"] = result.timestamp.dt.normalize()
    result["ticker"] = symbol.split(".")[0]
    result["source"] = "LSEG I/B/E/S"
    return result

def consensus(symbol, quarter, target):
    import lseg.data as ld
    reasons = []
    for ric in ids(symbol):
        try:
            h = ld.get_data(ric,fields=["TR.EPSMean(Period=FQ1).periodenddate",
                "TR.EPSMean(Period=FQ1).calcdate","TR.EPSMean(Period=FQ1)"],
                parameters={"SDate":str((target-pd.Timedelta(days=7)).date()),"EDate":str(target.date()),"Frq":"D"})
            mask = pd.to_datetime(h["Period End Date"]).dt.normalize().eq(quarter)
            mask &= pd.to_datetime(h["Calc Date"]).dt.normalize().eq(target)
            eps = pd.to_numeric(h.loc[mask,"Earnings Per Share - Mean"],errors="coerce").dropna().unique()
            if len(eps)==1 and np.isfinite(eps[0]):
                return float(eps[0])
            reasons.append(f"{ric}: {len(eps)} usable consensus values")
        except Exception as exc:
            reasons.append(str(exc))
    raise ValueError(" | ".join(reasons))

def pair(root, expiry, strike, day):
    import lseg.data as ld
    legs = []
    for alphabet in ("ABCDEFGHIJKL","MNOPQRSTUVWX"):
        month = alphabet[expiry.month-1]
        scale = 100 if strike < 1000 else 10
        if strike >= 1000:
            month = month.lower()
        suffix = "ABCDEFGHIJKL"[expiry.month-1]
        ric = f"{root}{month}{expiry:%d%y}{round(strike*scale):05d}.U^{suffix}{expiry:%y}"
        if strike >= 1000:
            terms = ld.get_data(ric,fields=["STRIKE_PRC","EXPIR_DATE"])
            if terms is None or len(terms)!=1:
                raise ValueError("Missing contract terms for "+ric)
            terms = terms.rename(columns=lambda x:str(x).upper().replace("_"," ")).iloc[0]
            k = next((terms[f] for f in ("STRIKE PRC","STRIKE PRICE","STRIKE") if f in terms),np.nan)
            exp = next((terms[f] for f in ("EXPIR DATE","EXPIRATION DATE","EXPIRY DATE") if f in terms),None)
            if not np.isclose(float(k),strike,atol=1e-6,rtol=0) or pd.to_datetime(exp)!=expiry:
                raise ValueError("Contract terms disagree for "+ric)
        q = history(ric,["BID","ASK"],day-pd.Timedelta(days=2),day+pd.Timedelta(days=2))
        bid, ask = q.loc[day,["BID","ASK"]]
        mid = (bid+ask)/2
        if not np.isfinite([bid,ask]).all() or not 0<bid<=ask or ask-bid>.25*mid:
            raise ValueError("Invalid or wide quote for "+ric)
        legs.append(dict(bid=bid,ask=ask,mid=mid))
    return legs

def options(row, e, prices, sessions):
    quote,front,back = dates(e.timestamp,sessions)
    spot = prices.at[quote,"spot"]
    row.update(quote_date=quote,front=front,back=back,spot=spot)
    # Large discrepancies between raw price changes and ex-dividend returns flag corporate actions.
    path = prices.reindex(sessions[(sessions>=quote)&(sessions<=back)])
    factor = (path.spot/path.spot.shift(1))/(1+path.retx)
    if not np.isfinite(spot) or spot<=0 or path.spot.isna().any() or not factor.iloc[1:].between(.998,1.002).all():
        raise ValueError("Missing prices or capital change in contract life")
    tf,tb = (front-quote).days/365,(back-quote).days/365
    ks = [i*2.5 for i in range(math.ceil(.99*spot/2.5),math.floor(1.01*spot/2.5)+1)]
    errors = []
    for k in sorted(ks,key=lambda k:(abs(k-spot),k)):
        try:
            f,b = pair(e.ticker,front,k,quote),pair(e.ticker,back,k,quote)
            def jump(short,long):
                return variance(b,long,k,spot,tb)-variance(f,short,k,spot,tf)*tb/tf
            mid=jump("mid","mid")
        except Exception as exc:
            errors.append(f"{k}: {exc}")
            continue
        row.update(strike=k,event_variance=mid,option_status="ok" if mid>=0 else "negative variance")
        for field,short,long in [("lower_variance","ask","bid"),("upper_variance","bid","ask")]:
            try:
                row[field]=jump(short,long)
            except ValueError as exc:
                row[field+"_issue"]=str(exc)
        return
    raise ValueError(" | ".join(errors) or "No strike within 1%")

def reaction(row,e,symbol,prices,sessions):
    d=e.announced
    prior=sessions[sessions<d]
    following=sessions[sessions>d]
    if d not in sessions or not len(prior) or not len(following):
        raise ValueError("Missing release session")
    clock=e.timestamp.strftime("%H:%M:%S")
    if clock>"16:00:00":
        a,b=d,following[0]
    elif "00:00:00"<clock<"09:30:00":
        a,b=prior[-1],d
    else:
        raise ValueError("Missing, boundary, intraday or early-close timing needs review")
    ca, cb=prices.at[a,"spot"],prices.at[b,"spot"]
    ret=prices.at[b,"retx"]
    if not np.isfinite([ca,cb,ret]).all() or min(ca,cb)<=0 or not np.isclose(cb/ca,1+ret,atol=.0002,rtol=0):
        raise ValueError("Price basis or daily return discrepancy")
    row.update(pre_close_date=a,post_close_date=b,close_to_close_pct=100*np.log(cb/ca))
    # Keep a usable close-to-close result even when the LSEG opening quote cannot be obtained.
    errors=[]
    for ric in ids(symbol):
        try:
            price=history(ric,["OPEN_PRC","TRDPRC_1"],a-pd.Timedelta(days=1),b+pd.Timedelta(days=1),True)
            opening=price.at[b,"OPEN_PRC"]
            if not np.isfinite(opening) or opening<=0 or not np.isclose(price.at[a,"TRDPRC_1"],ca,rtol=.001):
                raise ValueError("Stock prices disagree across sources")
            row["overnight_pct"]=100*np.log(opening/price.at[a,"TRDPRC_1"])
            return
        except Exception as exc:
            errors.append(str(exc))
    row["overnight_issue"]=" | ".join(errors)

def run(folder=Path("."), symbols=SYMBOLS, retry=False):
    import lseg.data as ld
    ld.open_session()
    folder=Path(folder)
    p=pd.read_csv(folder/"crsp_daily_panel.csv",parse_dates=["date"])
    if p.duplicated(["ticker","date"]).any():
        raise ValueError("Review duplicate issuer sessions or PERMNO changes first")
    sessions=pd.DatetimeIndex(p.date.unique()).sort_values()
    dest=folder/PRIVATE
    dest.mkdir(parents=True,exist_ok=True)
    calendars, records, coverage=[],[],[]
    for symbol in symbols:
        ticker=symbol.split(".")[0]
        print(f"Fetching quarterly records for {symbol}",flush=True)
        prices=p[p.ticker.eq(ticker)].set_index("date").sort_index()
        try:
            cal=calendar(symbol)
        except Exception as exc:
            coverage.append(dict(symbol=symbol,status=str(exc),candidates=0))
            print(symbol,"calendar unavailable",flush=True)
            continue
        n=int(cal.announced.dt.year.between(2021,2025).sum())
        coverage.append(dict(symbol=symbol,status="calendar returned",candidates=n))
        for e in cal.itertuples():
            in_sample=2021<=e.announced.year<=2025
            path=dest/(ticker+"_"+str(e.announced.date())+".csv")
            row={k:getattr(e,k) for k in ["ticker","announced","quarter_end","timestamp","actual","source"]}
            row.update(estimate=np.nan,consensus_asof=pd.NaT,price_date=pd.NaT,price_before=np.nan)
            cached=pd.read_csv(path) if path.exists() else pd.DataFrame()
            same=(len(cached)==1 and pd.Timestamp(cached.timestamp.iloc[0])==e.timestamp
                  and pd.Timestamp(cached.quarter_end.iloc[0])==e.quarter_end
                  and np.isclose(cached.actual.iloc[0],e.actual,equal_nan=True))
            if same and not retry:
                row=cached.iloc[0].to_dict()
            else:
                prior=sessions[sessions<e.announced]
                try:
                    if len(prior)<5 or (e.announced-prior[-1]).days>7:
                        raise ValueError("Prior CRSP sessions unavailable")
                    target=prior[-1]
                    row.update(price_date=prior[-5],price_before=prices.at[prior[-5],"spot"],
                               consensus_asof=target,estimate=consensus(symbol,e.quarter_end,target))
                except Exception as exc:
                    row["consensus_issue"]=str(exc)
                if in_sample:
                    try:
                        reaction(row,e,symbol,prices,sessions)
                    except Exception as exc:
                        row["reaction_issue"]=str(exc)
                    try:
                        options(row,e,prices,sessions)
                    except Exception as exc:
                        row.update(option_status="review",option_issue=str(exc))
                save(pd.DataFrame([row]),path)
            calendars.append(row)
            if in_sample:
                records.append(row)
                print(ticker, str(e.announced.date()),row.get("option_status"),flush=True)
        print(f"{symbol}: {n} releases in 2021–25",flush=True)
    save(pd.DataFrame(coverage),dest/"coverage.csv")
    if not calendars or not records:
        raise ValueError("No usable calendar returned. Inspect private_ibes_study/coverage.csv.")
    save(pd.DataFrame(calendars),dest/"calendar.csv")
    events=pd.DataFrame(records)
    save(events,dest/"events.csv")
    return events

def aggregate(events):
    summary=[]
    for estimate in ["event_variance","lower_variance"]:
        v=pd.to_numeric(events.get(estimate,pd.Series(np.nan,index=events.index)),errors="coerce")
        mid=pd.to_numeric(events.get("event_variance",pd.Series(np.nan,index=events.index)),errors="coerce")
        base=mid.ge(0)&np.isfinite(mid)&v.ge(0)&np.isfinite(v)
        returns=events.reindex(columns=["overnight_pct","close_to_close_pct"]).apply(pd.to_numeric,errors="coerce")
        for sample,mask in [("available by window",base),("both windows available",base&np.isfinite(returns).all(axis=1))]:
            for window in returns:
                use=mask&np.isfinite(returns[window])
                if not use.any(): continue
                actual=np.sqrt(np.mean(returns.loc[use,window]**2))
                implied=100*np.sqrt(v[use].mean())
                summary.append(dict(sample=sample,estimate=estimate,window=window,releases=int(use.sum()),
                    issuers=events.loc[use,"ticker"].nunique(),implied_rms_pct=implied,realized_rms_pct=actual,
                    gap_pp=implied-actual,above=int((10000*v[use]>returns.loc[use,window]**2).sum())))
    return pd.DataFrame(summary)
