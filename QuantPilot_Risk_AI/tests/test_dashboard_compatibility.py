"""Integration check against local artifacts, skipped when they are not installed."""
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

from risk_ai.config import DATASET_PATH, MODELS_DIR, PROJECT_DIR, REPORTS_DIR
from risk_ai.signals import SIGNAL_FIELDS, read_signals


@unittest.skipUnless(DATASET_PATH.is_file() and (MODELS_DIR / "latest.joblib").is_file(),
                     "Local dataset/model required for dashboard integration")
class DashboardCompatibilityTests(unittest.TestCase):
    def test_dashboard_and_both_csv_exports_still_work(self):
        import streamlit as st
        from streamlit.testing.v1 import AppTest
        captures = []
        original = st.download_button

        def capture(*args, **kwargs):
            data = kwargs.get("data", args[1] if len(args) > 1 else None)
            captures.append(pd.read_csv(io.BytesIO(data) if isinstance(data, bytes) else io.StringIO(data)))
            return original(*args, **kwargs)

        with tempfile.TemporaryDirectory() as tmp, \
                patch("risk_ai.signals.DEFAULT_ARCHIVE_PATH", Path(tmp) / "signals.sqlite3"), \
                patch("streamlit.download_button", side_effect=capture):
            app = AppTest.from_file(str(PROJECT_DIR / "app.py"), default_timeout=30).run()
            self.assertEqual(len(app.exception), 0)
            self.assertEqual(len(app.error), 0)
            self.assertEqual(app.dataframe[0].value.columns.tolist(), ["ticker", "predicted_label",
                "high_amplitude_score_pct", "signal_date", "target_date", "close", "signal_status", "trend"])
            self.assertNotIn("target_price", app.dataframe[0].value)
            self.assertNotIn("confidence", app.dataframe[0].value)
            first = captures[-1]
            self.assertTrue(set(SIGNAL_FIELDS).issubset(first.columns))
            self.assertTrue(first.signal_id.is_unique)
            self.assertEqual(len(read_signals(Path(tmp) / "signals.sqlite3")), len(first))
            app.run()
            self.assertEqual(first.generated_at_utc.tolist(), captures[-1].generated_at_utc.tolist())
            self.assertEqual(first.signal_id.tolist(), captures[-1].signal_id.tolist())
            if (REPORTS_DIR / "test_predictions.csv.gz").exists():
                app.sidebar.radio[0].set_value("Rejeu hors échantillon").run()
                next(button for button in app.button if button.label == "Rejouer cette séance").click().run()
                self.assertEqual(len(app.exception), 0)
                self.assertEqual(len(app.error), 0)
                self.assertIn("observed_class", captures[-1])
                self.assertIn("observed_label", captures[-1])
