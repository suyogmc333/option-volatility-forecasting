"""python robustness.py panel_checkpoint.csv"""
import sys
import numpy as np
import pandas as pd
from scipy.stats import norm

def dm(frame, benchmark, challenger, power, lag=3):
    d=frame[[benchmark,challenger,'realized','date']].dropna()
    loss=lambda col: (100*(d[col]-d.realized)).abs()**power
    x=(loss(benchmark)-loss(challenger)).groupby(d.date.dt.to_period('M')).mean().sort_index()
    u=(x-x.mean()).to_numpy()
    n=len(u)
    longvar=u@u/n
    for k in range(1,lag+1):
        longvar+=2*(1-k/(lag+1))*(u[k:]@u[:-k])/n
    se=np.sqrt(longvar/n)
    return n,x.mean(),x.mean()/se,2*norm.sf(abs(x.mean()/se))

def evaluate(file):
    d=pd.read_csv(file,parse_dates=['date','expiry']).query("status=='ok'").copy()
    assert not d.duplicated(['symbol','date']).any()
    d=d.sort_values('date')
    for day,group in d.groupby('date'):
        past=d[d.expiry<day]
        if past.date.nunique()<12:continue
        for key in ['mid_iv','hv']:
            # Equal stock-month weighting of strictly matured forecast errors.
            d.loc[group.index,key+'_adj']=(group[key]-(past[key]-past.realized).mean()).clip(lower=0)
    # A simple slow-moving historical benchmark from three previously completed option horizons.
    for stock,g in d.groupby('symbol'):
        for i,row in g.iterrows():
            old=g[g.expiry<row.date].tail(3)
            if len(old)==3 and (row.date-old.expiry.min()).days<125:
                d.loc[i,'history3']=np.sqrt((old.realized**2).mean())
    print('n:',len(d),'horizon:',(d.expiry-d.date).dt.days.agg(['min','max']).to_dict())
    print('absolute strike distance %:',(100*(d.strike/d.entry_spot-1).abs()).quantile([.5,.95,1]).to_dict())
    for cols in [['hv','mid_iv','ask_iv'],['hv','mid_iv','hv_adj','mid_iv_adj'],['hv','history3','mid_iv']]:
        sub=d.dropna(subset=cols)
        e=sub[cols].sub(sub.realized,axis=0)*100
        print(len(sub),pd.DataFrame(dict(bias=e.mean(),error_sd=e.std(ddof=0),mae=e.abs().mean(),rmse=(e.pow(2).mean())**.5)).round(4))
    for ref in ['hv','history3']:
        for power in [1,2]:
            for lag in [1,3,6]:
                print(ref,power,lag,dm(d,ref,'mid_iv',power,lag))
    return d
if __name__=='__main__': evaluate(sys.argv[1] if len(sys.argv)>1 else 'panel_checkpoint.csv')
