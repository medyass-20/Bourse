from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path.cwd()))
from QuantPilot_Risk_AI.risk_ai import daily_cycle

original_fetch = daily_cycle.fetch_prices
session = pd.Timestamp("2026-12-14")
columns = ["open", "high", "low", "close"]
yahoo_daily = np.array([636.5, 633.79998779296875, 622.3499755859375, 626.1199951171875])
# All 78 regular-session five-minute Yahoo bars were checked. The observed
# session maximum is 636.5. Preserve the daily closing print and daily volume.
observed_high = 636.5

def correct_incident_bar(prices):
    mask = prices.ticker.eq("DE") & prices.date.eq(session)
    if mask.sum() != 1:
        return prices
    observed = prices.loc[mask, columns].iloc[0].to_numpy(dtype=float)
    factor = observed[-1] / yahoo_daily[-1]
    if not (np.isfinite(factor) and factor > 0 and
            np.allclose(observed, yahoo_daily * factor, rtol=2e-7, atol=1e-6)):
        return prices
    prices = prices.copy()
    prices.loc[mask, "high"] = observed_high * factor
    print("Correction source DE 2026-12-14 : High=636,50 sur base Yahoo de référence (78 barres intrajournalières).", flush=True)
    return prices

def fetch_verified_prices(*args, **kwargs):
    prices, missing = original_fetch(*args, **kwargs)
    return correct_incident_bar(prices), missing

if __name__ == "__main__":
    daily_cycle.fetch_prices = fetch_verified_prices
    raise SystemExit(daily_cycle.main())
