from pathlib import Path
import pandas as pd, numpy as np, matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import colors
from matplotlib.collections import LineCollection
from matplotlib.ticker import FuncFormatter
from matplotlib.lines import Line2D
from matplotlib.dates import YearLocator,DateFormatter
O=Path('figures'); O.mkdir(exist_ok=True)
NAVY='#172C40'; TEAL='#007A77'; OCHRE='#B85924'; PLUM='#764E79'; BLUE='#47749C'; MUTE='#52677A'; PALE='#DCE5EB'; GRAY='#9DA8B3'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'text.color':NAVY,'axes.labelcolor':MUTE,'xtick.color':MUTE,'ytick.color':MUTE,'axes.spines.top':False,'axes.spines.left':False,'axes.spines.right':False,'axes.spines.bottom':False,'pdf.fonttype':42,'axes.axisbelow':True})
def tidy(a):
 a.grid(axis='y',color=PALE,lw=.65);a.tick_params(length=0)
def save(f,key):
 f.savefig(O/(key+'.pdf'),dpi=210,facecolor='white');plt.close(f)
d=pd.read_csv('daily_benchmark_results.csv',parse_dates=['date'])
gap=100*((d.hv60_entry_close-d.realized).abs()-(d.mid_iv-d.realized).abs())
d['gap']=gap
q=pd.read_csv('aapl_2021_2025_results.csv')
# Six common-sample forecasts; direct labels keep numerical comparisons accessible.
rankdata=pd.read_csv(O/'rolling_benchmark_results.csv' if (O/'rolling_benchmark_results.csv').exists() else 'rolling_benchmark_results.csv')
f,a=plt.subplots(figsize=(8,3.0));f.subplots_adjust(left=.33,right=.91,top=.98,bottom=.12)
models={'mid_iv':'Option midpoint','hv60_entry_close':'60-day, entry close','hv60':'60-day, prior close','garch_756':'GARCH, rolling','garch':'GARCH, expanding','hv':'21-day historical','loghar_756':'Log-HAR, rolling','har_756':'Level HAR, rolling','har':'Level HAR, expanding'}
v=rankdata[list(models)].sub(rankdata.realized,axis=0).abs().mean().sort_values()*100
a.barh(np.arange(len(v)),v,color=[TEAL if k=='mid_iv' else BLUE if k=='hv60_entry_close' else '#96ADBD' for k in v.index],height=.62)
for i,val in enumerate(v):a.text(val+.12,i,f'{val:.2f}',va='center',size=10,weight='bold')
a.set_yticks(range(len(v)),[models[k] for k in v.index]);a.invert_yaxis();a.set_xlim(0,9);a.set_xticks([0,2,4,6,8]);a.tick_params(length=0);a.grid(axis='x',color=PALE,lw=.6);save(f,'ranking')
# Matched simulations with actual close observations; weekends carry elapsed model time.
j=pd.read_csv('aapl_2026_first_option_test.csv').iloc[0]
actual=pd.read_csv('apple_january_closes.csv',parse_dates=['date']).set_index('date').close.loc['2026-01-05':'2026-01-16']
t=(actual.index-actual.index[0]).days.to_numpy()/365; frac=t/t[-1]; n=250000;r=2*np.log1p(.0372/2)
rng=np.random.default_rng(42);z=rng.normal(size=n)
w=np.column_stack([np.zeros(n),(rng.normal(size=(n,len(t)-1))*np.sqrt(np.diff(frac))).cumsum(axis=1)])
w+=(z-w[:,-1])[:,None]*frac
f,axs=plt.subplots(1,2,figsize=(8,3.05),sharey=True);f.subplots_adjust(left=.075,right=.98,bottom=.18,top=.85,wspace=.08)
for ax,sig,title,col in zip(axs,[j.historical_vol,j.mid_implied_vol],['9.54% trailing volatility','20.05% midpoint implied volatility'],[TEAL,PLUM]):
 paths=j.spot*np.exp((r-.5*sig**2)*t+sig*np.sqrt(t[-1])*w)
 if sig==j.historical_vol:assert abs(np.maximum(paths[:,-1]-270,0).mean()*np.exp(-r*t[-1])-j.monte_carlo_price)<1e-8
 # Count every path in narrow price bands interpolated only between displayed sessions.
 bins=np.linspace(222,320,260); xx=np.linspace(0,9,224); ix=np.minimum(xx.astype(int),8);fracx=xx-ix
 counts=np.column_stack([np.histogram(paths[:,i]*(1-k)+paths[:,i+1]*k,bins)[0] for i,k in zip(ix,fracx)])
 cmap=colors.LinearSegmentedColormap.from_list('runs',['#F7FAFC',col]);ax.imshow(np.ma.masked_equal(counts,0),origin='lower',extent=[0,9,bins[0],bins[-1]],norm=colors.LogNorm(1,50000),cmap=cmap,aspect='auto',interpolation='nearest',rasterized=True)
 ax.axhline(270,color='#627182',ls='--',lw=.85);ax.plot(np.arange(10),actual,color=OCHRE,lw=2,marker='o',ms=2.5);ax.set_xlim(0,9);ax.set_ylim(222,320)
 ax.set_xticks([0,4,5,9],['5','9','12','16']);ax.set_title(title,loc='left',weight='bold',fontsize=11);ax.set_xlabel('January trading session');ax.tick_params(length=0)
axs[0].yaxis.set_major_formatter(FuncFormatter(lambda a,b:f'${a:.0f}'))
save(f,'sim')
e=pd.read_csv('aapl_daily_equity_and_drawdowns.csv',parse_dates=['date'])
f,a=plt.subplots(figsize=(8,2.9));f.subplots_adjust(left=.095,right=.87,bottom=.16,top=.93)
for key,name,col in [('always_buy','Buy every call',BLUE),('original','Original rule',TEAL),('capped','Price cap',OCHRE)]:
 y=e[key+'_equity'];a.plot(e.date,y,lw=1.35,color=col,label=name);a.annotate(f'${y.iloc[-1]:,.0f}',(e.date.iloc[-1],y.iloc[-1]),xytext=(5,0),textcoords='offset points',color=col,va='center',weight='bold')
a.axhline(10000,ls=':',lw=.8,color=MUTE);a.legend(ncol=3,frameon=False,loc='upper left',fontsize=9);a.set_xlim(e.date.min(),e.date.max());a.xaxis.set_major_locator(YearLocator());a.xaxis.set_major_formatter(DateFormatter('%Y'));a.yaxis.set_major_formatter(FuncFormatter(lambda v,p:f'${v/1000:g}k'));tidy(a);save(f,'equity')
def randomize(frame):
 pnl=np.rint(frame.always_buy_pnl*100).to_numpy();k=int(frame.buy.sum());rng=np.random.default_rng(42)
 return np.concatenate([pnl[np.argpartition(rng.random((1000,len(frame))),k-1,axis=1)[:,:k]].sum(1)/100 for _ in range(100)])
f,axs=plt.subplots(1,2,figsize=(8,2.75),sharex=True,sharey=True);f.subplots_adjust(left=.06,right=.98,bottom=.23,top=.81,wspace=.1)
for a,frame,title in zip(axs,[q,q[q.signal_date!='2024-06-03']],['All 60 months','June 2024 removed']):
 totals=randomize(frame);model=frame.original_pnl.sum();bins=np.arange(-110,175,4);a.hist(totals,bins=bins,color='#A4BECA',edgecolor='white',lw=.35);a.axvline(model,color=OCHRE,lw=2);a.set_title(title,loc='left',size=11,weight='bold');a.set_yticks([]);a.set_xticks([-100,-50,0,50,100,150]);a.set_xlabel('Profit or loss per share ($)');a.tick_params(length=0);a.text(.96,.88,f'{(totals>=round(model,2)).mean():.1%} matched\nor beat the rule',ha='right',va='top',transform=a.transAxes,color=NAVY,fontsize=9)
save(f,'picks')
m=d.groupby('date').gap.mean();ex=d[d.symbol.ne('BLK.N')].groupby('date').gap.mean()
idx=((np.random.default_rng(42).integers(60,size=(20000,10,1))+np.arange(6))%60).reshape(20000,60);x=np.arange(1,61)
p=m.to_numpy()[idx].cumsum(1)/x; ends=p[:,-1];print('Bootstrap',m.mean(),np.quantile(ends,[.025,.975]))
f,(a,b)=plt.subplots(1,2,figsize=(8,3.5),gridspec_kw={'width_ratios':[1.95,1]});f.subplots_adjust(left=.06,right=.98,bottom=.2,top=.85,wspace=.23)
a.add_collection(LineCollection(np.stack([np.broadcast_to(x,p.shape),p],axis=-1),colors=[(.17,.43,.53,.022)],linewidths=.4,rasterized=True));a.plot(x,m.expanding().mean(),lw=2,color=OCHRE);a.axhline(0,color=MUTE,ls='--',lw=.8);a.set_xlim(1,60);a.set_ylim(p.min()-.2,p.max()+.2);a.set_xticks([1,12,24,36,48,60]);a.set_xlabel('Months in the running average');a.set_title('All 20,000 resampled histories',loc='left',weight='bold',size=11);tidy(a)
b.hist(ends,bins=42,color=BLUE,edgecolor='white',lw=.3)
for v in np.quantile(ends,[.025,.975]):b.axvline(v,color=NAVY,lw=1,ls='--')
b.axvline(m.mean(),color=OCHRE,lw=2);b.set_yticks([]);b.set_xlabel('Final advantage (points)');b.set_title('At month 60',loc='left',weight='bold',size=11);b.tick_params(length=0);save(f,'bootstrap')
from heatvector import heatmaps
heatmaps(d, O)
