import numpy as np
import pandas as pd


def attach_next_session_target(features: pd.DataFrame, prices: pd.DataFrame, market: pd.DataFrame) -> pd.DataFrame:
    """Join exact next market session highs/lows/closes; missing ticker sessions stay unlabeled."""
    sessions = pd.DatetimeIndex(pd.to_datetime(market.date).sort_values().unique())
    next_dates = pd.DataFrame({"date": sessions[:-1], "target_date": sessions[1:]})
    out = features.merge(next_dates, on="date", how="left", validate="many_to_one")
    future = prices[["date", "ticker", "high", "low", "close"]].rename(
        columns={"date": "target_date", "high": "high_next", "low": "low_next", "close": "close_next"}
    )
    out = out.merge(future, on=["ticker", "target_date"], how="left", validate="many_to_one")
    complete = out[["high_next", "low_next", "close_next"]].notna().all(axis=1) & out.close_next.gt(0)
    out["amplitude_next"] = np.nan
    out.loc[complete, "amplitude_next"] = 100 * (out.loc[complete, "high_next"] - out.loc[complete, "low_next"]) / out.loc[complete, "close_next"]
    return out


def threshold_from_train(train: pd.DataFrame, target_col="amplitude_next") -> float:
    values = train[target_col].dropna().to_numpy()
    if not len(values):
        raise ValueError("Impossible de calculer q: train sans cibles complètes.")
    return float(np.quantile(values, 2 / 3))


def labels_at_threshold(frame: pd.DataFrame, q: float, target_col="amplitude_next") -> pd.Series:
    if not np.isfinite(q):
        raise ValueError("Le seuil q doit être fini.")
    return (frame[target_col] >= q).astype("int8")

