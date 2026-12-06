"""python daily_models.py panel_checkpoint.csv crsp_daily_panel.csv"""
import sys
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.signal import lfilter
from robustness import dm

def garch(x,h):
    x=np.asarray(x)*100
    u=x*x
    if len(u)<252:return np.nan
    # Variance targeting; alpha,beta positive and alpha+beta<1 by construction.
    v=u.mean()
    def components(params):
        persistence, fraction=params
        a=persistence*fraction;b=persistence-a;w=v*(1-persistence)
        var=np.r_[v,lfilter([1],[1,-b],w+a*u[:-1],zi=[b*v])[0]]
        return a,b,w,var
    def objective(params):
        var=components(params)[-1]
        return np.mean(np.log(var)+u/var)
    fit=minimize(objective,[.95,.09],bounds=[(.01,.999),(.001,.999)],method='L-BFGS-B')
    if not fit.success:return np.nan
    a,b,w,var=components(fit.x)
    next_var=w+a*u[-1]+b*var[-1]
    # History ends before entry; forecast starts with the first return AFTER entry.
    f=v+(a+b)**np.arange(1,h+1)*(next_var-v)
    return np.sqrt(252*f.mean())/100

def compare(panel,prices,calendar):
    rows=[]
    for sym,grp in panel.groupby('symbol'):
        sub=prices[prices.ticker==sym.split('.')[0]].sort_values('date')
        if sub.empty or sub.date.duplicated().any():continue
        s=sub.set_index('date').retx
        s=np.log1p(s.reindex(calendar))
        for a in grp.itertuples():
            # Use contiguous observed history only.
            x=s.loc[s.index<a.date]
            if x.isna().any():x=x.loc[x.index>x[x.isna()].index[-1]]
            h=((calendar>a.date)&(calendar<=a.expiry)).sum()
            if len(x)<60 or not h:continue
            # Underlying identity/adjustment consistency with the original HV21 estimator.
            if abs(x.tail(21).std()*np.sqrt(252)-a.hv)>.005:continue
            g=garch(x,h)
            # HAR-type direct regression on daily/weekly/monthly close-to-close squared returns.
            u=x*x; features=pd.DataFrame({'day':u,'week':u.rolling(5).mean(),'month':u.rolling(21).mean()})
            # Skip one session after feature date, as the trade enters on the next close.
            target=u.rolling(h).mean().shift(-(h+1))
            train=features.assign(y=target).dropna()
            har=np.nan
            if len(train)>=252:
                X=np.column_stack([np.ones(len(train)),train.iloc[:,:3]])
                coef=np.linalg.lstsq(X,train.y,rcond=None)[0]
                har=np.sqrt(252*max(0.,np.r_[1.,features.iloc[-1]]@coef))
            rows.append(dict(symbol=sym,date=a.date,mid_iv=a.mid_iv,realized=a.realized,
                             hv=a.hv,hv60=x.tail(60).std()*np.sqrt(252),garch=g,har=har,
                             hv60_entry_close=s.loc[:a.date].tail(60).std(skipna=False)*np.sqrt(252)))
    out=pd.DataFrame(rows)
    if out.empty: raise ValueError("No eligible daily histories; check tickers, dates and adjustment conventions.")
    common=out.dropna()
    for frame,cols in [(out,['hv60','mid_iv']),(common,['hv','hv60','garch','har','mid_iv'])]:
        print(len(frame),frame[cols].sub(frame.realized,axis=0).abs().mean()*100)
    print('Entry-close HV60 MAE:', (common.hv60_entry_close-common.realized).abs().mean()*100)
    for col in ['hv60','garch','har','hv60_entry_close']:
        for power in [1,2]:
            if common.date.nunique()>=12:print(col,power,dm(common,col,'mid_iv',power))
    return out

if __name__=='__main__':
    p=pd.read_csv(sys.argv[1],parse_dates=['date','expiry']).query("status=='ok'")
    daily=pd.read_csv(sys.argv[2],parse_dates=['date'])
    calendar=pd.DatetimeIndex(daily.date.drop_duplicates().sort_values())
    # The option panel identifies observed US expiry sessions, including Jan 2, 2026.
    # CRSP ends Dec 31, 2025; include the expiry session for forecast horizon length.
    if calendar.max() == pd.Timestamp("2025-12-31") and p.expiry.max() == pd.Timestamp("2026-01-02"):
        calendar=calendar.union(pd.DatetimeIndex(["2026-01-02"]))
    if calendar.max() < p.expiry.max():raise ValueError("Incomplete exchange calendar for forecast horizons")
    compare(p,daily,calendar).to_csv("daily_benchmark_results.csv",index=False)
