import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

from risk_ai.config import MODELS_DIR, PROJECT_DIR
from risk_ai.inference import load_bundle
from risk_ai.runtime import load_runtime
from risk_ai.step6_followup import OUTPUT, run

PROFILE = OUTPUT / "runtime_demo.json"


@unittest.skipUnless(PROFILE.is_file(), "Step 6 profile required")
class FinalAcceptanceTests(unittest.TestCase):
    def test_profile_is_reversible_and_preserves_old_model(self):
        before = hashlib.sha256((MODELS_DIR / "latest.joblib").read_bytes()).hexdigest()
        with patch.dict(os.environ, {"QUANTPILOT_RUNTIME_CONFIG": str(PROFILE)}):
            selected = load_runtime()
            self.assertNotEqual(selected["models"], MODELS_DIR)
            _, meta = load_bundle(selected["models"] / "latest.joblib")
            self.assertEqual(meta["model_sha256"], hashlib.sha256((selected["models"] / "latest.joblib").read_bytes()).hexdigest())
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(load_runtime()["models"], MODELS_DIR)
        self.assertEqual(before, hashlib.sha256((MODELS_DIR / "latest.joblib").read_bytes()).hexdigest())

    def test_new_model_dashboard_fiche_and_exports_have_correct_fingerprints(self):
        import streamlit as st
        from streamlit.testing.v1 import AppTest
        profile = json.loads(PROFILE.read_text(encoding="utf-8"))
        expected = json.loads((Path(profile["models"]) / "latest.json").read_text())["model_sha256"]
        expected_eval = json.loads((Path(profile["models"]) / "evaluation.json").read_text())["model_sha256"]
        captures = []
        original = st.download_button

        def capture(*args, **kwargs):
            data = kwargs.get("data", args[1] if len(args) > 1 else None)
            captures.append(pd.read_csv(io.BytesIO(data) if isinstance(data, bytes) else io.StringIO(data), float_precision="round_trip"))
            return original(*args, **kwargs)

        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            shutil.copyfile(profile["archive"], tmp / "signals.sqlite3")
            profile["archive"] = str(tmp / "signals.sqlite3")
            config = tmp / "runtime.json"
            config.write_text(json.dumps(profile), encoding="utf-8")
            with patch.dict(os.environ, {"QUANTPILOT_RUNTIME_CONFIG": str(config)}), patch("streamlit.download_button", side_effect=capture):
                app = AppTest.from_file(str(PROJECT_DIR / "app.py"), default_timeout=40)
                app.session_state["home_mode"] = "Rejeu historique"
                app.run()
                self.assertFalse(app.exception)
                self.assertFalse(app.error)
                self.assertFalse(any(expected in caption.value for caption in app.caption))
                self.assertTrue(any(expected in item.value for item in app.markdown))
                self.assertEqual(set(captures[-1].model_sha256), {expected})
                self.assertEqual(set(captures[-1].signal_kind), {"historical_replay"})
                app.selectbox(key="current_action").set_value("MSFT").run()
                self.assertTrue(any(expected in item.value for item in app.markdown))
                self.assertFalse(app.exception)
                app.selectbox(key="dashboard_view").set_value("Signaux archivés").run()
                self.assertFalse(app.error)
                self.assertEqual(set(captures[-1].model_sha256), {expected})
                app.selectbox(key="dashboard_view").set_value("Rejeu hors échantillon").run()
                next(box for box in app.selectbox if box.label == "Rapport").set_value(Path(profile["reports"]) / "test_predictions.csv.gz").run()
                next(button for button in app.button if button.label == "Rejouer cette séance").click().run()
                self.assertFalse(app.exception)
                self.assertFalse(app.error)
                self.assertIn("observed_class", captures[-1])
                self.assertEqual(set(captures[-1].model_sha256), {expected_eval})
                self.assertNotEqual(expected, expected_eval)
                self.assertEqual(set(captures[-1].decision_threshold), {.5})
                self.assertTrue(captures[-1].amplitude_threshold_q.eq(captures[-1].q).all())

    def test_pending_prospective_resume_does_not_download_before_close(self):
        archive = OUTPUT / "prospective/signals.sqlite3"
        if not archive.exists():
            self.skipTest("Real prospective archive not yet present")
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / "prospective").mkdir()
            shutil.copyfile(archive, out / "prospective/signals.sqlite3")
            with patch("risk_ai.step6_followup.OUTPUT", out), \
                    patch("risk_ai.step6_followup.current_session", return_value=(pd.Timestamp("2026-12-07T15:00:00Z"),
                        pd.Timestamp("2026-12-04"), {"target_date": pd.Timestamp("2026-12-07"),
                        "target_open_at_utc": pd.Timestamp("2026-12-07T14:30:00Z"), "target_close_at_utc": pd.Timestamp("2026-12-07T21:00:00Z")})), \
                    patch("yfinance.download", side_effect=AssertionError("No download before target close")):
                status = run(refresh_outcomes=True)
                self.assertEqual(status["status"], "pending")
                self.assertEqual(status["signals"], 100)
                self.assertEqual(status["prospective_sessions_observed"], 0)

    def test_outcome_resume_uses_recorded_q_without_vix_or_reloading_model(self):
        from risk_ai.presentation import read_archive
        archive = OUTPUT / "prospective/signals.sqlite3"
        if not archive.exists():
            self.skipTest("Real prospective archive not yet present")
        # A simulated close in a temporary copy only; never adds an observed real session.
        originals = read_archive(archive)
        quotes = pd.DataFrame({"date": pd.Timestamp("2026-12-07"), "ticker": originals.ticker,
            "open": 101., "high": 104., "low": 100., "close": 102., "volume": 1000.})
        now = pd.Timestamp("2026-12-07T21:01:00Z")
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / "prospective").mkdir()
            shutil.copyfile(archive, out / "prospective/signals.sqlite3")
            with patch("risk_ai.step6_followup.OUTPUT", out), \
                    patch("risk_ai.step6_followup.current_session", return_value=(now, pd.Timestamp("2026-12-07"),
                        {"target_date": pd.Timestamp("2026-12-08"), "target_open_at_utc": pd.Timestamp("2026-12-08T14:30:00Z"),
                         "target_close_at_utc": pd.Timestamp("2026-12-08T21:00:00Z")})), \
                    patch("risk_ai.inference._utc_now", return_value=now), \
                    patch("yfinance.download", return_value=quotes), \
                    patch("src.ingestion.fetch_prices", return_value=(quotes, [])), \
                    patch("src.ingestion.fetch_market", side_effect=AssertionError("VIX not needed for outcome")), \
                    patch("risk_ai.step6_followup.load_bundle", side_effect=AssertionError("Use recorded q, not a new model")):
                status = run(refresh_outcomes=True)
                self.assertEqual(status["status"], "observed")
                self.assertEqual(status["target_session"], "2026-12-07")
                result = read_archive(out / "prospective/signals.sqlite3")
                amplitude = 100 * 4 / 102
                self.assertTrue(result.observed_amplitude.eq(amplitude).all())
                self.assertTrue(result.observed_class.eq((amplitude >= result.amplitude_threshold_q).astype(int)).all())
