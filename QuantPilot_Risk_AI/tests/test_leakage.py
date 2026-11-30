import pandas as pd
import unittest
from risk_ai.validation import get_walk_forward_splits


class LeakageTests(unittest.TestCase):
 def test_chronological_splits_purge_labels_crossing_boundaries(self):
    frame = pd.DataFrame({"date": pd.to_datetime(["2021-11-12", "2021-11-15", "2022-11-14", "2022-11-15"]),
        "target_date": pd.to_datetime(["2021-11-15", "2021-11-16", "2022-11-15", "2022-11-16"])})
    name, train, valid = next(get_walk_forward_splits(frame))
    self.assertEqual(name, "fold_1")
    self.assertFalse(train.iloc[0])  # its label reaches validation start
    self.assertTrue(valid.iloc[1])
    self.assertFalse(valid.iloc[2])

