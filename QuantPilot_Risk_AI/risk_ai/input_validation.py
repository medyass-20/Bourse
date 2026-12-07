"""Validate and normalize copies of the two input tables; never repair missing bars."""
from datetime import date, datetime

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_complex_dtype

PRICE_COLUMNS = ["date", "ticker", "open", "high", "low", "close", "volume"]
MARKET_COLUMNS = ["date", "sp500", "vix"]


def _columns(frame, columns, label):
    if not frame.columns.is_unique:
        raise ValueError(f"Colonnes dupliquées dans {label}.")
    missing = sorted(set(columns) - set(frame.columns))
    if missing:
        raise ValueError(f"Colonnes absentes dans {label}: {missing}")
    if frame.empty:
        raise ValueError(f"Table {label} vide.")
    return frame[columns].copy()


def _dates(values, label):
    allowed = values.map(lambda v: isinstance(v, (str, date, datetime, np.datetime64)))
    if not allowed.all() or values.isna().any():
        raise ValueError(f"Dates manquantes ou invalides dans {label}.")
    try:
        dates = pd.to_datetime(values, errors="raise", format="mixed")
        if dates.isna().any() or dates.dt.tz is not None or not dates.eq(dates.dt.normalize()).all():
            raise ValueError("dates de séance attendues, sans heure ni fuseau")
    except (ValueError, TypeError, AttributeError, OverflowError) as exc:
        raise ValueError(f"Dates invalides dans {label}: {exc}") from exc
    return dates


def _numbers(frame, columns, label):
    for col in columns:
        if (is_bool_dtype(frame[col]) or is_complex_dtype(frame[col])
                or frame[col].map(lambda v: isinstance(v, (bool, np.bool_, complex))).any()):
            raise ValueError(f"Valeurs numériques invalides dans {label}.{col}.")
        try:
            values = pd.to_numeric(frame[col], errors="raise")
            finite = np.isfinite(values.to_numpy(dtype=float, na_value=np.nan)).all()
        except (ValueError, TypeError, OverflowError) as exc:
            raise ValueError(f"Valeurs numériques invalides dans {label}.{col}.") from exc
        if not finite:
            raise ValueError(f"Valeurs manquantes ou non finies dans {label}.{col}.")
        frame[col] = values


def normalize_prices(prices):
    prices = _columns(prices, PRICE_COLUMNS, "prices")
    prices["date"] = _dates(prices.date, "prices")
    if not prices.ticker.map(lambda v: isinstance(v, str)).all():
        raise ValueError("Tickers manquants ou invalides dans prices.")
    prices["ticker"] = prices.ticker.astype("string").str.strip().str.upper()
    if not prices.ticker.str.fullmatch(r"[A-Z][A-Z0-9]*(?:[.\-][A-Z0-9]+)*", na=False).all():
        raise ValueError("Tickers vides ou invalides dans prices.")
    if prices.duplicated(["ticker", "date"]).any():
        raise ValueError("Doublons ticker/date dans prices.")
    ohlc = ["open", "high", "low", "close"]
    _numbers(prices, [*ohlc, "volume"], "prices")
    if prices[ohlc].le(0).any(axis=None):
        raise ValueError("Les prix OHLC doivent être strictement positifs.")
    if prices.volume.lt(0).any():
        raise ValueError("Les volumes doivent être non négatifs.")
    # Keep the existing tolerance for machine-rounding noise at equal OHLC bounds.
    tol = prices[ohlc].abs().max(axis=1).clip(lower=1) * 1e-12
    bad = ((prices.low > prices.high + tol) | (prices.low > prices.open + tol)
           | (prices.low > prices.close + tol) | (prices.high + tol < prices.open)
           | (prices.high + tol < prices.close))
    if bad.any():
        raise ValueError(f"Lignes OHLCV incohérentes: {int(bad.sum())}.")
    return prices.sort_values(["ticker", "date"]).reset_index(drop=True)


def normalize_market(market):
    market = _columns(market, MARKET_COLUMNS, "market")
    market["date"] = _dates(market.date, "market")
    if market.date.duplicated().any():
        raise ValueError("Dates dupliquées dans market.")
    _numbers(market, ["sp500", "vix"], "market")
    if market[["sp500", "vix"]].le(0).any(axis=None):
        raise ValueError("Les niveaux S&P 500 et VIX doivent être strictement positifs.")
    return market.sort_values("date").reset_index(drop=True)


def normalize_sources(prices, market):
    prices, market = normalize_prices(prices), normalize_market(market)
    if not prices.date.isin(market.date).all():
        raise ValueError("Des dates OHLCV sont absentes du calendrier market.parquet.")
    return prices, market
