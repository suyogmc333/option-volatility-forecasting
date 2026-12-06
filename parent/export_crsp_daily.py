"""Run in WRDS Jupyter. Exports date-valid US daily price returns and raw prices."""
import pandas as pd
import wrds
from IPython.display import FileLink, display
tickers="AAPL MSFT JPM UNH JNJ V PG HD MRK KO PEP WMT MCD CSCO IBM CAT GS HON AXP NKE DIS BA CVX XOM ABT TGT UPS LOW BLK LMT".split()
db=wrds.Connection()
try:
    choices=db.raw_sql("""select table_schema,table_name from information_schema.columns
       where table_schema like 'crsp%%' and table_name in ('wrds_dsfv2_query','dsf_v2')
       and column_name in ('ticker','permno','dlyprc','dlyretx','dlycaldt')
       group by 1,2 having count(distinct column_name)=5""")
    if choices.empty:
        raise RuntimeError("In WRDS use CRSP Annual Update / Stock Version 2 / Daily Stock File; export Ticker, PERMNO, DlyCalDt, DlyPrc, DlyRetx for the 30 symbols, 2018-01-01 through 2026-01-09.")
    chosen=None
    for schema,table in choices.itertuples(index=False,name=None):
        if not (schema.replace('_','').isalnum() and table.replace('_','').isalnum()): continue
        query=f"""select ticker,permno,dlycaldt as date,dlyprc as spot,dlyretx as retx
           from {schema}.{table} where dlycaldt between '2018-01-01' and '2026-01-09'
           and ticker in %(names)s order by 1,3"""
        try: x=db.raw_sql(query,params={'names':tuple(tickers)})
        except Exception as exc:
            print(schema, table, str(exc)[:150]);continue
        if chosen is None or len(x)>len(chosen):chosen=x
        if x.ticker.nunique()==30 and str(x.date.max())[:10]>='2026-01-02': break
    if chosen is None or chosen.empty:raise RuntimeError("No eligible CRSP records")
    chosen.to_csv('crsp_daily_panel.csv',index=False)
    print(chosen.groupby('ticker').date.agg(['min','max','count']))
    display(FileLink('crsp_daily_panel.csv'))
finally: db.close()
