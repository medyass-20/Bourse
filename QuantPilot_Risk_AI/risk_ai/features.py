import numpy as np
import pandas as pd
from .config import FEATURES


def build_features(prices: pd.DataFrame, market: pd.DataFrame) -> pd.DataFrame:
    """Build close-of-session features. Every rolling window ends on date J."""
    p = prices.sort_values(["ticker", "date"]).copy()
    groups = p.groupby("ticker", sort=False, group_keys=False)
    p["_log_return"] = groups["close"].transform(lambda s: np.log(s / s.shift(1)))
    p["DailyRange"] = (p.high - p.low) / p.close
    for n in (5, 10, 20, 60):
        p[f"RV{n}"] = groups["_log_return"].transform(
            lambda s, w=n: s.rolling(w, min_periods=w).std(ddof=1) * np.sqrt(252)
        )
    p["RV5_RV20"] = p.RV5 / p.RV20
    p["Range5"] = groups["DailyRange"].transform(lambda s: s.rolling(5, min_periods=5).mean())
    prev_close = groups["close"].shift(1)
    true_range = pd.concat([
        p.high - p.low, (p.high - prev_close).abs(), (p.low - prev_close).abs()
    ], axis=1).max(axis=1)
    p["ATR14Normalized"] = true_range.groupby(p.ticker, sort=False).transform(
        lambda s: s.rolling(14, min_periods=14).mean()
    ) / p.close
    ma20 = groups["close"].transform(lambda s: s.rolling(20, min_periods=20).mean())
    sd20 = groups["close"].transform(lambda s: s.rolling(20, min_periods=20).std(ddof=0))
    p["BollingerWidth20"] = 4 * sd20 / ma20
    p["Return1"] = p["_log_return"]
    for n in (5, 20):
        p[f"Return{n}"] = groups["close"].transform(lambda s, w=n: np.log(s / s.shift(w)))
    p["MaxAbsReturn5"] = groups["_log_return"].transform(
        lambda s: s.abs().rolling(5, min_periods=5).max()
    )
    p["DownsideVol20"] = groups["_log_return"].transform(
        lambda s: s.clip(upper=0).pow(2).rolling(20, min_periods=20).mean().pow(0.5) * np.sqrt(252)
    )
    p["Drawdown20"] = p.close / groups["close"].transform(
        lambda s: s.rolling(20, min_periods=20).max()
    ) - 1
    p["RelativeVolume20"] = p.volume / groups["volume"].transform(
        lambda s: s.rolling(20, min_periods=20).mean()
    )
    p["VolumeChange5"] = groups["volume"].transform(lambda s: np.log(s / s.shift(5)))
    p["Gap"] = np.log(p.open / prev_close)

    m = market.sort_values("date").copy()
    m["_sp_return"] = np.log(m.sp500 / m.sp500.shift(1))
    m["SP500Return5"] = np.log(m.sp500 / m.sp500.shift(5))
    m["SP500Vol20"] = m["_sp_return"].rolling(20, min_periods=20).std(ddof=1) * np.sqrt(252)
    m["VIX"] = m.vix
    m["VIXChange5"] = np.log(m.vix / m.vix.shift(5))
    p = p.merge(m[["date", "SP500Return5", "SP500Vol20", "VIX", "VIXChange5"]], on="date", how="left", validate="many_to_one")
    p = p.replace([np.inf, -np.inf], np.nan)
    return p[["date", "ticker", *FEATURES]].copy()


def validate_ohlcv(prices: pd.DataFrame) -> None:
    if prices.duplicated(["ticker", "date"]).any():
        raise ValueError("Doublons ticker/date.")
    # OHLC values are floats; allow machine-rounding noise at equal high/close or low/close.
    tol = prices[["open", "high", "low", "close"]].abs().max(axis=1).clip(lower=1) * 1e-12
    bad = ((prices.low > prices.high + tol) | (prices.low > prices.open + tol) |
           (prices.low > prices.close + tol) | (prices.high + tol < prices.open) |
           (prices.high + tol < prices.close) | (prices.volume < 0))
    if bad.any():
        raise ValueError(f"Lignes OHLCV incohérentes: {int(bad.sum())}.")

