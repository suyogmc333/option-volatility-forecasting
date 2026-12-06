"""Exercise the forecast functions on generated returns. No market data are read."""
import numpy as np
import pandas as pd
from daily_models import garch
from rolling_check import WINDOW, har_models


def main():
    horizon = 21
    rng = np.random.default_rng(2026)
    returns = pd.Series(rng.normal(0, 0.015, WINDOW + 1 + horizon))
    history = returns.iloc[:WINDOW]
    # The observation immediately after training is the entry session.
    future = returns.iloc[WINDOW + 1:]
    har, log_har = har_models(history, horizon)
    forecasts = pd.Series({
        "60-day historical": history.tail(60).std() * np.sqrt(252),
        "Rolling GARCH": garch(history, horizon),
        "Rolling HAR": har,
        "Rolling log-HAR": log_har,
    })
    if not np.isfinite(forecasts).all():
        raise RuntimeError("A forecast could not be fitted.")
    realized = future.std() * np.sqrt(252)
    print("Synthetic example | 756 training sessions, 21 subsequent returns")
    print(f"Realized annualized volatility: {realized:.2%}")
    print(pd.DataFrame({"forecast_pct":100 * forecasts,
                        "absolute_error_pp":100 * (forecasts - realized).abs()}).round(3))


if __name__ == "__main__":
    main()
