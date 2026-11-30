import numpy as np
import pandas as pd
import unittest
from risk_ai.config import FEATURES
from risk_ai.features import build_features, validate_ohlcv


def sample_data(n=90):
    dates = pd.bdate_range("2024-01-01", periods=n)
    rows = []
    for ticker, factor in [("AAA", 1.0), ("BBB", 1.2)]:
        close = 100 * factor * np.exp(np.arange(n) * 0.001)
        for i, date in enumerate(dates):
            rows.append((date, ticker, close[i] * 1.001, close[i] * 1.02, close[i] * .98, close[i], 1000 + i))
    p = pd.DataFrame(rows, columns=["date", "ticker", "open", "high", "low", "close", "volume"])
    m = pd.DataFrame({"date": dates, "sp500": 4000 * np.exp(np.arange(n) * .0002), "vix": 18 + np.arange(n) * .01})
    return p, m


class FeatureTests(unittest.TestCase):
  def test_builds_exact_22_features_and_preserves_absolute_values(self):
    p, m = sample_data()
    result = build_features(p, m)
    self.assertEqual(result.columns.tolist(), ["date", "ticker", *FEATURES])
    self.assertEqual(len(FEATURES), 22)
    self.assertTrue(result.RV20.dropna().ge(0).all())


  def test_ohlcv_validation_rejects_inconsistent_prices_and_duplicates(self):
    p, _ = sample_data(25)
    validate_ohlcv(p)
    with_duplicate = pd.concat([p, p.iloc[[0]]], ignore_index=True)
    with self.assertRaises(ValueError):
        validate_ohlcv(with_duplicate)
    p.loc[0, "low"] = p.loc[0, "high"] + 1
    with self.assertRaises(ValueError):
        validate_ohlcv(p)
