"""python -m src.november_parquets : données du signal et de son évaluation."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
from urllib.parse import quote
from urllib.request import Request, urlopen

import exchange_calendars as xc
import numpy as np
import pandas as pd

from src.colab_pipeline import _atomic_parquet, _daily_feature_batch
from src.ingestion import load_tickers
from src.prepare_session import history
from src.cleaning import quarantine_prices


def full_history(symbol, start, end):
    lo = int(start.tz_localize("UTC").timestamp())
    hi = int((end + pd.Timedelta(days=1)).tz_localize("UTC").timestamp())
    url = (f"https://query1.finance.yahoo.com/v8/finance/chart/{quote(symbol)}"
           f"?period1={lo}&period2={hi}&interval=1d")
    with urlopen(Request(url, headers={"User-Agent":"Mozilla/5.0"}), timeout=45) as response:
        result = json.load(response)["chart"]["result"][0]
    dates = pd.to_datetime(result["timestamp"], unit="s", utc=True).tz_convert("America/New_York")
    bars = pd.DataFrame(result["indicators"]["quote"][0])
    adjusted = pd.Series(result["indicators"]["adjclose"][0]["adjclose"])
    cols = ["open", "high", "low", "close"]
    bars[cols] = bars[cols].mul(adjusted / bars.close, axis=0)
    return bars.assign(date=dates.tz_localize(None).normalize(), ticker=symbol)


def prepare(root=None, data_dir=None):
    root = Path(root or Path(__file__).resolve().parents[1])
    folder = Path(data_dir or root / "data/processed")
    symbols = load_tickers(root / "tickers.txt")
    signal, target = pd.Timestamp("2026-11-25"), pd.Timestamp("2026-11-27")
    prices = pd.read_parquet(folder / "prices.parquet")
    market = pd.read_parquet(folder / "market.parquet")
    prices = prices.loc[prices.ticker.isin(symbols)].copy()
    prices["date"] = pd.to_datetime(prices.date)
    market["date"] = pd.to_datetime(market.date)
    # Une séance commune permet de vérifier la continuité des ajustements.
    anchor = min(prices.date.max(), market.date.max(), signal)
    cal = xc.get_calendar("XNYS", start=anchor - pd.Timedelta(days=8), end=target + pd.Timedelta(days=3))
    sessions = cal.sessions_in_range(anchor, target).tz_localize(None)
    if set(prices.loc[prices.date.eq(anchor), "ticker"]) != set(symbols):
        raise ValueError("Séance de raccord incomplète dans prices.parquet.")
    if prices.date.max() < target or market.date.max() < signal:
        with ThreadPoolExecutor(max_workers=3) as pool:
            bars = list(pool.map(lambda symbol: history(symbol, sessions), [*symbols, "^GSPC", "^VIX"]))
        new = pd.concat(bars[:-2], ignore_index=True)
        old_anchor = prices.loc[prices.date.eq(anchor)].set_index("ticker").loc[symbols]
        new_anchor = new.loc[new.date.eq(anchor)].set_index("ticker").loc[symbols]
        # Rebaser uniquement si les quatre prix partagent le même facteur.
        cols = ["open", "high", "low", "close"]
        ratio = new_anchor.close / old_anchor.close
        revised = (not np.allclose(old_anchor[cols].mul(ratio, axis=0), new_anchor[cols], rtol=1e-5)
                   or not np.array_equal(old_anchor.volume, new_anchor.volume))
        first_price, first_market = prices.date.min(), market.date.min()
        past = prices.loc[prices.date.le(anchor)].copy()
        past[cols] = past[cols].mul(past.ticker.map(ratio), axis=0)
        prices = pd.concat([past, new.loc[new.date.gt(anchor)]], ignore_index=True)
        m = pd.DataFrame({"date": sessions, "sp500": bars[-2].close.to_numpy(), "vix": bars[-1].close.to_numpy()})
        revised |= not np.allclose(m.iloc[0][["sp500","vix"]].astype(float),
                                   market.loc[market.date.eq(anchor), ["sp500","vix"]].iloc[0], rtol=1e-5)
        market = pd.concat([market.loc[market.date.le(anchor)], m.loc[m.date.gt(anchor)]])
        if revised:
            print("Raccord révisé : récupération de l'historique ajusté complet.", flush=True)
            with ThreadPoolExecutor(max_workers=4) as pool:
                raw = list(pool.map(lambda s: full_history(s, first_price, target), symbols))
            prices, _ = quarantine_prices(pd.concat(raw, ignore_index=True))
            indices = [full_history(s, first_market, signal).set_index("date").close.rename(c)
                       for s, c in (("^GSPC", "sp500"), ("^VIX", "vix"))]
            market = pd.concat(indices, axis=1).dropna().reset_index()
    lot = _daily_feature_batch(prices, market, signal)
    observed = prices.loc[prices.date.eq(target), ["date", "ticker", "open", "close"]].copy()
    if lot.empty or set(observed.ticker) != set(symbols) or observed.ticker.duplicated().any():
        raise ValueError("Couverture insuffisante pour créer les Parquet.")
    for filename, frame in (("seance_2026-11-25.parquet", lot), ("prix_2026-11-27.parquet", observed)):
        _atomic_parquet(folder / filename, frame)
        print(folder / filename, len(frame), "actions")


if __name__ == "__main__":
    prepare()
