"""Score the rolling fits from the bundled forecasts in decimal volatility units."""
import numpy as np
import pandas as pd
from robustness import dm

d = pd.read_csv('rolling_benchmark_results.csv', parse_dates=['date'])
cols = ['mid_iv','hv60_entry_close','hv60','hv','garch','garch_756','har','har_756','loghar_756']
assert len(d) == 1765 and not d.duplicated(['symbol','date']).any()
errors = 100*d[cols].sub(d.realized,axis=0)
assert np.isfinite(errors).all().all()
print(pd.DataFrame(dict(bias=errors.mean(),mae=errors.abs().mean(),rmse=errors.pow(2).mean().pow(.5))).round(4))
for col in cols[1:]:
    print(col,'monthly advantage / test z / p', dm(d,col,'mid_iv',1)[1:])
