"""Exercise the daily cycle with a fixed NYSE clock and separate archives."""

import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

# The documented test discovery also runs from the QuantPilot_Risk_AI directory.
with patch.object(sys, "path", [str(Path(__file__).resolve().parents[2]), *sys.path]):
    from QuantPilot_Risk_AI.risk_ai import daily_cycle, inference
    from QuantPilot_Risk_AI.risk_ai.config import FEATURES
    from QuantPilot_Risk_AI.risk_ai.presentation import read_archive
    from QuantPilot_Risk_AI.risk_ai.session_calendar import _nyse_schedule, session_pair
    from QuantPilot_Risk_AI.risk_ai.signals import issue_signals


class DailyCycleTests(unittest.TestCase):
    day = pd.Timestamp("2026-12-11")
    now = pd.Timestamp("2026-12-14T00:51:00Z")

    def setUp(self):
        directory = self.enterContext(TemporaryDirectory())
        self.work = Path(directory) / "work"
        self.seed = Path(directory) / "previous.sqlite3"
        self.archive = self.work / "daily_signals.sqlite3"
        schedule = _nyse_schedule(self.day.year)
        dates = schedule.loc[schedule.date.between("2026-08-03", self.day), "date"].to_numpy()
        i = np.arange(len(dates))
        close = 100 + i * 0.1 + np.sin(i)
        self.prices = pd.DataFrame({
            "date": dates, "ticker": "AAPL", "open": close, "high": close * 1.02,
            "low": close * 0.99, "close": close, "volume": 1000 + i,
        })
        self.market = pd.DataFrame({"date": dates, "sp500": 4000 + i, "vix": 18 + i * 0.01})
        old_day = pd.Timestamp("2026-12-10")
        frame = pd.DataFrame({"date": [old_day], "ticker": ["AAPL"], **{name: [1.] for name in FEATURES}})
        old_model = {"model": {"class": 1}, "model_name": "majority", "version": "previous",
                     "q": 10., "decision_threshold": 0.5}
        old_metadata = {"model_sha256": "a" * 64, "last_target_date": "2026-11-13"}
        with patch.object(inference, "_utc_now", return_value=pd.Timestamp("2026-12-10T22:00:00Z")):
            issue_signals(frame, old_model, old_metadata, archive_path=self.seed, signal_kind="prospective")
        self.seed_digest = hashlib.sha256(self.seed.read_bytes()).hexdigest()
        self.clock = self.enterContext(patch.object(inference, "_utc_now", return_value=self.now))
        self.enterContext(patch.object(daily_cycle, "current_session",
                                     side_effect=lambda: (self.clock(), self.day, session_pair(self.day))))
        self.enterContext(patch.object(daily_cycle, "load_tickers", return_value=["AAPL"]))
        self.prices_fetch = self.enterContext(patch.object(daily_cycle, "fetch_prices", return_value=(self.prices, [])))
        self.market_fetch = self.enterContext(patch.object(daily_cycle, "fetch_market", return_value=self.market))
        self.enterContext(patch.object(daily_cycle, "verify_preparation"))

    def run_cycle(self):
        result = daily_cycle.run(self.work, seed_archive=self.seed)
        self.assertEqual(result, json.loads((self.work / "daily_status.json").read_text(encoding="utf-8")))
        self.assertEqual(self.seed_digest, hashlib.sha256(self.seed.read_bytes()).hexdigest())
        self.assertEqual((result["J"], result["J_plus_1"]), ("2026-12-11", "2026-12-14"))
        return result

    def test_available_publishes_and_completes_previous_result_with_original_q(self):
        result = self.run_cycle()
        self.assertEqual(result["status"], "published", result)
        self.assertEqual(result["published_at_utc"], self.now.isoformat())
        self.assertEqual(result["outcomes_added"], 1)
        snapshot = self.work / "snapshot_2026-12-11"
        self.assertTrue((snapshot / "prices.parquet").is_file())
        self.assertTrue((snapshot / "risk_dataset.parquet").is_file())
        archived = read_archive(self.archive).set_index("target_date")
        old = archived.loc["2026-12-11"]
        new = archived.loc["2026-12-14"]
        self.assertEqual(old.amplitude_threshold_q, 10.)
        self.assertAlmostEqual(old.observed_amplitude, 3.)
        self.assertEqual(old.observed_class, 0)
        self.assertGreater(old.observed_amplitude, new.amplitude_threshold_q)
        self.assertEqual(new.result_status, "pending")
        approved = daily_cycle.selected_model() / "latest.json"
        self.assertEqual(new.model_sha256, json.loads(approved.read_text(encoding="utf-8"))["model_sha256"])

    def test_late_quotes_keep_last_publication(self):
        self.prices_fetch.return_value = (self.prices[self.prices.date.lt(self.day)], [])
        result = self.run_cycle()
        self.assertEqual(result["status"], "waiting_for_data")
        self.assertEqual(result["latest_price_session"], "2026-12-10")
        self.assertIsNone(result["published_at_utc"])
        self.assertEqual(result["last_published"]["J_plus_1"], "2026-12-11")
        self.assertEqual(result["outcomes_added"], 0)
        self.assertEqual(len(read_archive(self.archive)), 1)
        self.assertFalse((self.work / "snapshot_2026-12-11").exists())
        self.market_fetch.assert_not_called()

    def test_retry_reuses_publication_without_duplicates(self):
        first = self.run_cycle()
        self.assertEqual(first["status"], "published", first)
        original = read_archive(self.archive)
        self.prices_fetch.reset_mock()
        self.clock.return_value += pd.Timedelta(minutes=10)
        second = self.run_cycle()
        self.assertEqual(second["status"], "already_published")
        self.assertEqual(first["published_at_utc"], second["published_at_utc"])
        pd.testing.assert_frame_equal(original, read_archive(self.archive))
        self.prices_fetch.assert_not_called()

    def test_market_open_blocks_publication_but_allows_outcomes(self):
        self.clock.return_value = session_pair(self.day)["target_open_at_utc"]
        result = self.run_cycle()
        self.assertEqual(result["status"], "window_closed")
        self.assertIsNone(result["published_at_utc"])
        self.assertEqual(result["outcomes_added"], 1)
        self.assertEqual(len(read_archive(self.archive)), 1)
        self.market_fetch.assert_not_called()

    def test_delayed_index_allows_outcome_without_loading_model(self):
        self.market_fetch.return_value = self.market[self.market.date.lt(self.day)]
        with patch.object(inference, "load_bundle") as load:
            result = self.run_cycle()
        self.assertEqual(result["status"], "waiting_for_data")
        self.assertEqual(result["outcomes_added"], 1)
        self.assertEqual(len(read_archive(self.archive)), 1)
        load.assert_not_called()

    def test_invalid_quotes_are_rejected(self):
        self.prices.loc[self.prices.date.eq(self.day), "high"] = -1.
        result = self.run_cycle()
        self.assertEqual(result["status"], "error")
        self.assertIn("OHLC", result["reason"])
        self.assertEqual(len(read_archive(self.archive)), 1)
