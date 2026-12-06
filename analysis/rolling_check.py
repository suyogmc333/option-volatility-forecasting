"""python rolling_check.py panel_after_recovery.csv crsp_daily_panel.csv"""
import sys
import numpy as np
import pandas as pd
from daily_models import garch
from robustness import dm

WINDOW = 756
FLOOR = 1e-8  # Variance of a one-basis-point daily return, decimal units.

def har_models(history, horizon):
    squared = history ** 2
    predictors = pd.DataFrame({"daily": squared, "weekly": squared.rolling(5).mean(),
                               "monthly": squared.rolling(21).mean()})
    target = squared.rolling(horizon).mean().shift(-(horizon + 1))
    joined = predictors.assign(target=target).dropna()
    train_x = joined.iloc[:, :3].to_numpy()
    train_y = joined.target.to_numpy()
    last = predictors.iloc[-1].to_numpy()
    def fit(x, y, query):
        design = np.column_stack([np.ones(len(y)), x])
        coef = np.linalg.lstsq(design, y, rcond=None)[0]
        return np.r_[1.,query] @ coef, y - design @ coef
    level, _ = fit(train_x, train_y, last)
    to_log = lambda a: np.log(np.maximum(a, FLOOR))
    centre, residual = fit(to_log(train_x), to_log(train_y), to_log(last))
    # Retransform to mean variance using only in-window training residuals.
    variance = np.exp(centre) * np.mean(np.exp(residual))
    return np.sqrt(252*max(level,0.0)), np.sqrt(252*variance)

def rolling_forecasts(panel, daily):
    calendar = pd.DatetimeIndex(daily.date.unique()).sort_values()
    # Expiries in the frozen panel are verified exchange sessions.
    calendar = calendar.union(pd.DatetimeIndex(panel.expiry.unique())).sort_values()
    rows = []
    for symbol, group in panel.groupby("symbol"):
        history = daily[daily.ticker.eq(symbol.split(".")[0])].set_index("date")
        if history.index.has_duplicates: raise ValueError(symbol)
        returns = np.log1p(history.retx.reindex(calendar))
        for row in group.itertuples():
            x = returns.loc[returns.index < row.date].tail(WINDOW)
            if len(x) != WINDOW or x.isna().any(): raise ValueError((symbol,row.date,"history"))
            if abs(x.tail(21).std()*np.sqrt(252)-row.hv)>.005: raise ValueError((symbol,row.date,"HV21"))
            h = int(((calendar > row.date) & (calendar <= row.expiry)).sum())
            har, loghar = har_models(x,h)
            rows.append((symbol,row.date,garch(x,h),har,loghar))
    return pd.DataFrame(rows,columns=["symbol","date","garch_756","har_756","loghar_756"])

if __name__ == "__main__":
    panel = pd.read_csv(sys.argv[1],parse_dates=["date","expiry"]).query("status=='ok'")
    prices = pd.read_csv(sys.argv[2],parse_dates=["date"])
    rolling = rolling_forecasts(panel, prices)
    base = pd.read_csv("daily_benchmark_results.csv",parse_dates=["date"])
    out = base.merge(rolling,on=["symbol","date"],validate="one_to_one",how="left")
    if len(out)!=len(panel) or out.isna().any().any():raise ValueError("Incomplete comparison")
    out.to_csv("rolling_benchmark_results.csv",index=False)
    for col in ["mid_iv","hv60_entry_close","hv60","garch","garch_756","har","har_756","loghar_756"]:
        e=100*(out[col]-out.realized)
        print(col, 'bias MAE RMSE',e.mean(),e.abs().mean(),np.sqrt((e**2).mean()))
        if col!='mid_iv':
            print('absolute / squared paired:',dm(out,col,'mid_iv',1),dm(out,col,'mid_iv',2))
