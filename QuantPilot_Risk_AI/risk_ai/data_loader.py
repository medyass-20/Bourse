from pathlib import Path
import pandas as pd
from .input_validation import normalize_sources


def load_sources(prices_path, market_path):
    """Read only the processed OHLCV and market parquet inputs."""
    prices_path, market_path = Path(prices_path), Path(market_path)
    if not prices_path.is_file() or not market_path.is_file():
        raise FileNotFoundError("Les deux fichiers processed prices/market sont requis.")
    return normalize_sources(pd.read_parquet(prices_path), pd.read_parquet(market_path))

