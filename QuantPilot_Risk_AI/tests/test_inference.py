import pandas as pd
import unittest
from risk_ai.config import FEATURES
from risk_ai.inference import predict_frame, observed_class_for_date, load_bundle
import json
import joblib
from unittest.mock import patch


class InferenceTests(unittest.TestCase):
 def test_inference_rejects_model_trained_after_historical_signal(self):
    bundle = {"features": FEATURES, "model_name": "majority", "model": {"class": 0}, "q": 2., "decision_threshold": .5}
    metadata = {"features": FEATURES, "training_end": "2024-01-10", "last_target_date": "2024-01-10"}
    frame = pd.DataFrame([{**{f: 1. for f in FEATURES}, "date": pd.Timestamp("2024-01-01"), "ticker": "A"}])
    with self.assertRaises(ValueError):
        predict_frame(frame, bundle, metadata, signal_date="2024-01-01")


 def test_cannot_score_unobserved_target_session(self):
    frame = pd.DataFrame({"date": [pd.Timestamp("2024-01-01")], "high_next": [None], "low_next": [None], "close_next": [None], "amplitude_next": [None]})
    with self.assertRaises(ValueError):
        observed_class_for_date(frame, "2024-01-01", 2.3)


 @patch("risk_ai.inference._utc_now", return_value=pd.Timestamp("2024-01-02T22:00:00Z"))
 def test_prediction_ignores_future_columns_and_rejects_missing_features(self, clock):
    bundle = {"features": FEATURES, "model_name": "majority", "model": {"class": 1}, "q": 2., "decision_threshold": .5, "version": "test"}
    metadata = {"features": FEATURES, "training_end": "2023-12-31", "model_sha256": "0" * 64}
    row = {**{f: 1. for f in FEATURES}, "date": pd.Timestamp("2024-01-02"), "ticker": "A"}
    before = predict_frame(pd.DataFrame([row]), bundle, metadata, signal_date="2024-01-02")
    after = predict_frame(pd.DataFrame([{**row, "future_close": -999999}]), bundle, metadata, signal_date="2024-01-02")
    self.assertTrue(before.equals(after))
    with self.assertRaises(ValueError):
        predict_frame(pd.DataFrame([{k: v for k, v in row.items() if k != FEATURES[0]}]), bundle, metadata)


 def test_bundle_feature_compatibility(self):
    import tempfile
    from pathlib import Path
    bundle = {"features": FEATURES, "model_name": "majority", "model": {"class": 0}, "q": 2., "decision_threshold": .5}
    with tempfile.TemporaryDirectory() as temp:
        model_path = Path(temp) / "latest.joblib"
        meta_path = Path(temp) / "latest.json"
        joblib.dump(bundle, model_path)
        meta_path.write_text(json.dumps({"features": FEATURES}), encoding="utf-8")
        loaded, metadata = load_bundle(model_path, meta_path)
    self.assertEqual(loaded["features"], FEATURES)
    self.assertEqual(metadata["features"], FEATURES)
