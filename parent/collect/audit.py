"""Run with the existing monthly ZIP and results CSV in the current folder."""
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import ndtr
from scipy.stats import ttest_ind

def call(spot, strike, t, r, sigma):
    w = sigma * np.sqrt(t)
    d = (np.log(spot/strike) + r*t)/w + w/2
    return spot*ndtr(d) - strike*np.exp(-r*t)*ndtr(d-w)

def iv(price, spot, strike, t, r):
    if not max(0., spot-strike*np.exp(-r*t)) < price < spot:
        return np.nan
    return brentq(lambda sigma: call(spot,strike,t,r,sigma)-price, 1e-8, 20.)

def run():
    with ZipFile("aapl_monthly_2021_2025.zip") as z:
        close = pd.read_csv(z.open("daily_closes.csv"),parse_dates=["date"]).set_index("date").close
    q = pd.read_csv("aapl_2021_2025_results.csv",parse_dates=["signal_date","entry_date","expiry"])
    dividends = pd.read_csv(Path(__file__).with_name("dividends.csv"),parse_dates=["declared","ex_date","payment"])
    ret = np.log(close).diff()
    hv = ret.rolling(21).std().shift(1)*np.sqrt(252)
    rows = []
    for a in q.itertuples():
        day = a.entry_date
        t = (a.expiry-day).days/365
        r = 2*np.log1p(a.treasury_yield_pct/200)
        ds = dividends[(dividends.declared < day)&(dividends.ex_date > day)&(dividends.ex_date <= a.expiry)]
        pv = (ds.amount*np.exp(-r*(ds.payment-day).dt.days/365)).sum()
        spot = close[day]-pv
        model = call(spot,a.strike,t,r,hv[day])
        fmid = iv((a.entry_bid+a.entry_ask)/2,spot,a.strike,t,r)
        fask = iv(a.entry_ask,spot,a.strike,t,r)
        realized = ret[(ret.index>day)&(ret.index<=a.expiry)].std()*np.sqrt(252)
        rows.append([day,hv[day],fmid,fask,realized,model,model>a.entry_ask,a.always_buy_pnl/a.entry_ask])
    out = pd.DataFrame(rows,columns=["date","hv","mid_iv","ask_iv","realized","model","snapshot_buy","premium_return"])
    print("Annualized MAE in percentage points:",(out[["hv","mid_iv","ask_iv"]].sub(out.realized,axis=0).abs().mean()*100).round(3).to_dict())
    print("Valid forecasts:",out[["hv","mid_iv","ask_iv"]].count().to_dict())
    for name,b in [("original",q.buy),("precommitted cap",q.capped_buy),("entry snapshot",out.snapshot_buy)]:
        print(name,int(b.sum()),"buys;",round(q.always_buy_pnl[b].sum(),2),"P&L per share;",
              round(100*out.premium_return[b].mean(),2),"% mean premium return")
    for values in [q.always_buy_pnl,out.premium_return]:
        print("Welch bought minus skipped",ttest_ind(values[q.buy],values[~q.buy],equal_var=False))
    print("Mean trade returns, original:",out.groupby(q.buy).premium_return.mean().to_dict())
    out.to_csv("aapl_entry_audit.csv", index=False)

if __name__ == "__main__":
    run()
