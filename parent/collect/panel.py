"""Run in CodeBook beside the monthly Apple ZIP. Re-run after transient gaps."""
from pathlib import Path
from zipfile import ZipFile
import pandas as pd
import numpy as np
import lseg.data as ld
from audit import call, iv

# Fixed convenience universe. History of a security is not proof of point-in-time index membership.
universe = """AAPL.O MSFT.O JPM.N UNH.N JNJ.N V.N PG.N HD.N MRK.N
KO.N PEP.O WMT.N MCD.N CSCO.O IBM.N CAT.N GS.N HON.O
AXP.N NKE.N DIS.N BA.N CVX.N XOM.N ABT.N TGT.N UPS.N
LOW.N BLK.N LMT.N""".split()

def prices(ric, adjustment):
    start = pd.Timestamp("2020-11-02")
    finish = pd.Timestamp("2026-01-09")
    periods = [(start, finish, [ric])]
    if ric == "WMT.N":
        periods = [
            (start, pd.Timestamp("2025-12-08"), ["WMT.N", "WMT.N^L25"]),
            (pd.Timestamp("2025-12-09"), finish, ["WMT.O", "WMT.OQ"]),
        ]

    chunks = []
    for begin, end, candidates in periods:
        for year in range(begin.year, end.year + 1):
            first = max(begin, pd.Timestamp(year=year, month=1, day=1))
            last = min(end, pd.Timestamp(year=year, month=12, day=31))
            for code in candidates:
                try:
                    df = ld.get_history(
                        universe=code, fields=["TRDPRC_1"], adjustments=[adjustment],
                        interval="1D", start=str((first-pd.Timedelta(days=3)).date()),
                        end=str((last+pd.Timedelta(days=3)).date()))
                    if df is None or df.empty or "TRDPRC_1" not in df:
                        columns = [] if df is None else list(df.columns)
                        raise ValueError(f"Missing close field or empty response; columns={columns}")
                    s = pd.to_numeric(df["TRDPRC_1"], errors="coerce").astype("float64")
                    s.index = pd.to_datetime(s.index, utc=True).tz_convert(None).normalize()
                    s = s.sort_index().loc[first:last].dropna()
                    if s.empty or not s.index.is_unique or not (s > 0).all():
                        raise ValueError("No usable unique daily closes in requested period")
                    chunks.append(s)
                    break
                except Exception as exc:
                    print(f"{code} {adjustment} {first.date()} to {last.date()}: {exc}", flush=True)
    if not chunks:
        raise ValueError(f"No usable TRDPRC_1 history for {ric} ({adjustment})")
    return pd.concat(chunks).sort_index()

def quote(root, k, exp, day, put):
    letter=("MNOPQRSTUVWX" if put else "ABCDEFGHIJKL")[exp.month-1]
    if not 0 < k < 1000:
        raise ValueError("Strike outside verified RIC format")
    suffix="ABCDEFGHIJKL"[exp.month-1]
    ric=f"{root}{letter}{exp:%d%y}{k*100:05d}.U^{suffix}{exp:%y}"
    df=ld.get_history(universe=ric,fields=["BID","ASK"],interval="1D",
                      start=str((day-pd.Timedelta(days=3)).date()),end=str((day+pd.Timedelta(days=2)).date()))
    df.index=pd.to_datetime(df.index,utc=True).tz_convert(None).normalize()
    bid,ask=pd.to_numeric(df.loc[day,["BID","ASK"]],errors="raise").astype(float)
    if not 0 < bid <= ask or not np.isfinite(ask):
        raise ValueError("Invalid two-sided option quote")
    return bid,ask

def run():
    ld.open_session()
    with ZipFile("aapl_monthly_2021_2025.zip") as z:
        calendar=pd.read_csv(z.open("daily_closes.csv"),parse_dates=["date"]).date
        months=pd.read_csv(z.open("monthly_quotes.csv"),parse_dates=["signal_date","entry_date","expiry"])
    rates=pd.read_csv(Path(__file__).with_name("rates.csv"),parse_dates=["date"]).set_index("date").percent
    out=Path("panel_checkpoint.csv")
    rows={}
    if out.exists():
        rows={(r["symbol"],r["date"]):r for r in pd.read_csv(out).to_dict("records")}
    for ric in universe:
        if all(rows.get((ric,str(d.date())),{}).get("status")=="ok" for d in months.entry_date):
            continue
        try:
            raw=prices(ric,"unadjusted").reindex(calendar)
            adjusted=prices(ric,"CCH").reindex(calendar)
            ret=np.log(adjusted.where(adjusted>0)).diff()
            hv=ret.rolling(21).std().shift()*np.sqrt(252)
            underlying_error=""
        except Exception as exc:
            underlying_error=f"{ric}: {type(exc).__name__}: {exc}"
            print(underlying_error, flush=True)
        for row in months.itertuples():
            day=row.entry_date; exp=row.expiry; key=(ric,str(day.date()))
            if rows.get(key,{}).get("status")=="ok":continue
            rec=dict(symbol=ric,date=key[1],expiry=str(exp.date()))
            try:
                if underlying_error:raise ValueError(underlying_error)
                prior=raw.shift().loc[row.signal_date]
                if not np.isfinite(prior): raise ValueError("Missing prior stock close")
                k=int(5*np.floor(prior/5+.5))
                window=ret[(ret.index>day)&(ret.index<=exp)]
                if window.isna().any() or not np.isfinite(hv[day]): raise ValueError("Missing stock returns")
                # Flag capital changes during contract life; ordinary strike conventions may break.
                factors=(raw/adjusted).loc[row.signal_date:exp]
                if factors.isna().any() or factors.max()/factors.min()>1.01:
                    raise ValueError("Missing stock level or potential contract adjustment")
                cb,ca=quote(ric.split('.')[0],k,exp,day,False)
                pb,pa=quote(ric.split('.')[0],k,exp,day,True)
                r=2*np.log1p(rates.asof(row.signal_date)/200); t=(exp-day).days/365
                cm=(cb+ca)/2; pm=(pb+pa)/2
                # Approximate discounted forward via matched call-put parity at the same daily snapshot.
                prepaid=cm-pm+k*np.exp(-r*t)
                midiv=iv(cm,prepaid,k,t,r); askiv=iv(ca,prepaid,k,t,r)
                if not np.isfinite([midiv,askiv]).all():raise ValueError("IV outside model bounds")
                model=call(prepaid,k,t,r,hv[day])
                rec.update(strike=k,entry_spot=raw[day],expiry_spot=raw[exp],bid=cb,ask=ca,
                           put_bid=pb,put_ask=pa,hv=hv[day],mid_iv=midiv,ask_iv=askiv,
                           realized=window.std()*np.sqrt(252),snapshot_buy=model>ca,
                           premium_return=max(raw[exp]-k,0)/ca-1,status="ok")
            except Exception as exc:
                rec["status"]=type(exc).__name__+": "+str(exc)[:240]
            rows[key]=rec
            tmp=out.with_suffix(".tmp")
            pd.DataFrame(rows.values()).to_csv(tmp,index=False);tmp.replace(out)
        print(ric,sum(v["status"]=="ok" for (name,_),v in rows.items() if name==ric),"/60",flush=True)
    d=pd.DataFrame(rows.values());valid=d[d.status=="ok"].copy()
    print(len(valid),"usable of",len(d),"stock-months")
    if len(valid):
        err=valid[["hv","mid_iv","ask_iv"]].sub(valid.realized,axis=0).abs()
        print("MAE (annualized percentage points)",(100*err.mean()).to_dict())
        monthly=(err.hv-err.mid_iv).groupby(valid.date).mean()
        print("Mean month-level paired error difference (HV minus mid IV), pp:",100*monthly.mean())
if __name__=="__main__":
    run()
