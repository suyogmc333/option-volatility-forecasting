"""In LSEG: %run recover_quotes.py panel_checkpoint.csv crsp_daily_panel.csv
Requires the original monthly Apple ZIP for the contract calendar and rates.csv.
Writes a separate augmented panel and all failed lookup diagnostics.
"""
import sys
from zipfile import ZipFile
from pathlib import Path
import numpy as np
import pandas as pd
import lseg.data as ld
from audit import call, iv


def verify_terms(ric, strike, expiry):
    fields = ["STRIKE_PRC", "EXPIR_DATE"]
    data = ld.get_data(universe=[ric], fields=fields)
    if data is None or len(data) != 1:
        raise ValueError(f"No unique contract terms for {ric}")
    normalized = {str(column).strip().upper().replace("_", " "): column for column in data}
    def get(names):
        for name in names:
            if name in normalized:
                return data[normalized[name]].iloc[0]
        raise ValueError(f"Missing contract terms for {ric}, fields returned: {list(data.columns)}")
    returned_strike = float(get(["STRIKE PRC", "STRIKE PRICE", "STRIKE"]))
    returned_expiry = pd.to_datetime(str(get(["EXPIR DATE","EXPIRATION DATE","EXPIRY DATE"])), errors="coerce")
    if not np.isclose(returned_strike,strike,rtol=0,atol=1e-6) or pd.isna(returned_expiry) or returned_expiry.date()!=expiry.date():
        raise ValueError(f"Contract terms missing or inconsistent for {ric}")

def leg(root,k,exp,day,put):
    month=('MNOPQRSTUVWX' if put else 'ABCDEFGHIJKL')[exp.month-1]
    scale=100 if k<1000 else 10
    code=month if k<1000 else month.lower()
    suffix='ABCDEFGHIJKL'[exp.month-1]
    ric=f'{root}{code}{exp:%d%y}{int(k*scale):05d}.U^{suffix}{exp:%y}'
    if k>=1000:
        verify_terms(ric,k,exp)
    q=ld.get_history(universe=ric,fields=['BID','ASK'],interval='1D',
                     start=str((day-pd.Timedelta(days=4)).date()),end=str((day+pd.Timedelta(days=2)).date()))
    if q is None or q.empty: raise ValueError(f'No history for {ric}')
    q.index=pd.to_datetime(q.index,utc=True).tz_convert(None).normalize()
    if day not in q.index:raise ValueError(f'No same-day quote for {ric}')
    b,a=q.loc[day,['BID','ASK']].astype(float)
    if not 0<b<=a or not np.isfinite(a):raise ValueError(f'Invalid quote for {ric}')
    return b,a,ric

def run():
    d=pd.read_csv(sys.argv[1],parse_dates=['date','expiry'])
    hist=pd.read_csv(sys.argv[2],parse_dates=['date'])
    with ZipFile('aapl_monthly_2021_2025.zip') as z:
        dates=pd.read_csv(z.open('monthly_quotes.csv'),parse_dates=['entry_date','signal_date']).set_index('entry_date')
        cal=pd.DatetimeIndex(pd.read_csv(z.open('daily_closes.csv'),parse_dates=['date']).date)
    rates=pd.read_csv(Path(__file__).with_name('rates.csv'),parse_dates=['date']).set_index('date').percent
    ld.open_session()
    todo=d.loc[d.symbol.isin(['WMT.N','BLK.N']) & d.status.ne('ok')]
    for i,row in todo.iterrows():
        try:
            root=row.symbol.split('.')[0];day=row.date;exp=row.expiry;signal=dates.loc[day,'signal_date']
            hist1=hist[hist.ticker==root].set_index('date').reindex(cal)
            if hist1.permno.loc[signal:exp].nunique()!=1:raise ValueError('Check underlying identity')
            s=hist1.spot.abs();rx=np.log1p(hist1.retx)
            if hist1.loc[signal:exp,['spot','retx']].isna().any().any():raise ValueError('Incomplete underlying history')
            # Reject returns inconsistent with raw held-contract share units over this period.
            split=(s.pct_change(fill_method=None)+1)/(hist1.retx+1)
            if (split.loc[signal:exp]-1).abs().max()>.01:raise ValueError('Capital change: verify OCC terms manually')
            k=int(np.floor(s.shift().loc[signal]/5+.5)*5)
            cb,ca,cric=leg(root,k,exp,day,False);pb,pa,pric=leg(root,k,exp,day,True)
            r=2*np.log1p(rates.asof(signal)/200);t=(exp-day).days/365
            cm=(cb+ca)/2;prepaid=cm-(pb+pa)/2+k*np.exp(-r*t)
            if abs(prepaid/s[day]-1)>.05:raise ValueError('Matched forward differs from raw spot by >5%')
            mid=iv(cm,prepaid,k,t,r);ask=iv(ca,prepaid,k,t,r)
            hv=rx.rolling(21).std().shift().loc[day]*np.sqrt(252);real=rx[(rx.index>day)&(rx.index<=exp)].std()*np.sqrt(252)
            if not np.isfinite([hv,real,mid,ask]).all():raise ValueError('Incomplete forecast inputs')
            updates=dict(entry_spot=s[day],expiry_spot=s[exp],strike=k,bid=cb,ask=ca,put_bid=pb,put_ask=pa,
                         hv=hv,realized=real,mid_iv=mid,ask_iv=ask,snapshot_buy=call(prepaid,k,t,r,hv)>ca,
                         premium_return=max(s[exp]-k,0)/ca-1,status='ok',call_ric=cric,put_ric=pric,
                         underlying_source='CRSP price and return ex ordinary distributions')
            for col,value in updates.items(): d.loc[i,col]=value
        except Exception as exc:
            d.loc[i,'recovery_error']=str(exc)[:400]
    d.to_csv('panel_after_recovery.csv',index=False)
    print(d.groupby('symbol').status.apply(lambda s:s.eq('ok').sum()))
if __name__=='__main__':run()
