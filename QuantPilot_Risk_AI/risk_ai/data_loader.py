from pathlib import Path
import pandas as pd

PRICE_COLUMNS = ["date", "ticker", "open", "high", "low", "close", "volume"]
MARKET_COLUMNS = ["date", "sp500", "vix"]


def load_sources(prices_path, market_path):
    """Read only the processed OHLCV and market parquet inputs."""
    prices_path, market_path = Path(prices_path), Path(market_path)
    if not prices_path.is_file() or not market_path.is_file():
        raise FileNotFoundError("Les deux fichiers processed prices/market sont requis.")
    prices = pd.read_parquet(prices_path)
    market = pd.read_parquet(market_path)
    for frame, expected, label in ((prices, PRICE_COLUMNS, "prices"), (market, MARKET_COLUMNS, "market")):
        missing = sorted(set(expected) - set(frame.columns))
        if missing:
            raise ValueError(f"Colonnes absentes dans {label}: {missing}")
    prices = prices[PRICE_COLUMNS].copy()
    market = market[MARKET_COLUMNS].copy()
    prices["date"] = pd.to_datetime(prices["date"]).dt.normalize()
    market["date"] = pd.to_datetime(market["date"]).dt.normalize()
    prices["ticker"] = prices["ticker"].astype("string").str.strip().str.upper()
    if prices.duplicated(["ticker", "date"]).any():
        raise ValueError("Doublons ticker/date dans prices.parquet.")
    if market["date"].duplicated().any():
        raise ValueError("Dates dupliquées dans market.parquet.")
    if not set(prices.date).issubset(set(market.date)):
        raise ValueError("Des dates OHLCV sont absentes du calendrier market.parquet.")
    return prices.sort_values(["ticker", "date"]).reset_index(drop=True), market.sort_values("date").reset_index(drop=True)

