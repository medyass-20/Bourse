import numpy as np
import pandas as pd
import unittest
from risk_ai.labels import attach_next_session_target, threshold_from_train, labels_at_threshold


class LabelTests(unittest.TestCase):
 def test_target_uses_next_market_session_not_next_calendar_day(self):
    dates = pd.to_datetime(["2024-07-03", "2024-07-05", "2024-07-08"])
    market = pd.DataFrame({"date": dates, "sp500": [1, 2, 3], "vix": [10, 11, 12]})
    prices = pd.DataFrame({"date": dates, "ticker": ["A"] * 3, "high": [10, 12, 15], "low": [9, 10, 12], "close": [9.5, 11, 13]})
    features = pd.DataFrame({"date": dates, "ticker": ["A"] * 3, "x": [1, 2, 3]})
    out = attach_next_session_target(features, prices, market)
    self.assertEqual(out.loc[0, "target_date"], dates[1])
    self.assertAlmostEqual(out.loc[0, "amplitude_next"], 100 * (12 - 10) / 11)
    self.assertTrue(pd.isna(out.loc[2, "amplitude_next"]))


 def test_threshold_is_derived_from_train_values(self):
    train = pd.DataFrame({"amplitude_next": [1., 2., 3., 30.]})
    q = threshold_from_train(train)
    self.assertEqual(q, np.quantile(train.amplitude_next, 2 / 3))
    self.assertEqual(labels_at_threshold(pd.DataFrame({"amplitude_next": [q - .01, q]}), q).tolist(), [0, 1])
