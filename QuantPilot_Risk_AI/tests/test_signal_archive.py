import hashlib
import io
import json
from contextlib import closing
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

from risk_ai.config import FEATURES
from risk_ai.inference import load_bundle, predict_frame
from risk_ai.session_calendar import CalendarCoverageError, session_pair
from risk_ai.signals import (SIGNAL_FIELDS, archive_signals, associate_results,
                             issue_signals, read_signals)


def schedule():
    # July 4 is a holiday; July 3 closes early. Friday's next session is Monday.
    return pd.DataFrame({"date": ["2024-07-03", "2024-07-05", "2024-07-08"],
        "open": ["2024-07-03T13:30:00Z", "2024-07-05T13:30:00Z", "2024-07-08T13:30:00Z"],
        "close": ["2024-07-03T17:00:00Z", "2024-07-05T20:00:00Z", "2024-07-08T20:00:00Z"]})


def fixtures():
    frame = pd.DataFrame([{**{f: 1. for f in FEATURES}, "date": pd.Timestamp("2024-07-03"),
                           "ticker": ticker} for ticker in ["AAA", "BBB"]])
    bundle = {"features": FEATURES, "model_name": "majority", "model": {"class": 1},
              "q": 3., "decision_threshold": .5, "version": "test-1"}
    metadata = {"features": FEATURES, "last_target_date": "2024-07-02", "model_sha256": "a" * 64}
    return frame, bundle, metadata


def target_prices():
    return pd.DataFrame({"date": pd.to_datetime(["2024-07-05", "2024-07-05"]), "ticker": ["AAA", "BBB"],
        "open": [100., 100.], "high": [104., 101.], "low": [100., 100.],
        "close": [102., 100.5], "volume": [1000., 1000.]})


class SignalArchiveTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "signals.sqlite3"
        self.frame, self.bundle, self.metadata = fixtures()
        self.calendar = schedule()

    def issue(self, **kwargs):
        return issue_signals(self.frame, self.bundle, self.metadata, archive_path=self.path,
                             calendar=self.calendar, **kwargs)

    def test_session_choice_holiday_weekend_dst_and_early_close(self):
        self.assertEqual(session_pair("2024-07-03", self.calendar)["target_date"], pd.Timestamp("2024-07-05"))
        self.assertEqual(session_pair("2024-07-05", self.calendar)["target_date"], pd.Timestamp("2024-07-08"))
        # Check the real XNYS calendar, including the DST change and Thanksgiving.
        dst = session_pair("2024-11-01")
        self.assertEqual(dst["target_date"], pd.Timestamp("2024-11-04"))
        self.assertEqual(dst["target_open_at_utc"], pd.Timestamp("2024-11-04T14:30:00Z"))
        holiday = session_pair("2026-11-25")
        self.assertEqual(holiday["target_date"], pd.Timestamp("2026-11-27"))
        self.assertEqual(holiday["target_close_at_utc"], pd.Timestamp("2026-11-27T18:00:00Z"))

    @patch("risk_ai.inference._utc_now", return_value=pd.Timestamp("2024-07-03T18:00:00Z"))
    def test_complete_contract_without_any_target_price(self, clock):
        result = predict_frame(self.frame, self.bundle, self.metadata, calendar=self.calendar)
        self.assertTrue(set(SIGNAL_FIELDS).issubset(result.columns))
        self.assertTrue(result.target_date.eq(pd.Timestamp("2024-07-05")).all())
        self.assertTrue(result.signal_kind.eq("prospective").all())
        self.assertTrue(result.generated_at_utc.eq(clock.return_value).all())
        self.assertTrue(result.model_sha256.eq(self.metadata["model_sha256"]).all())
        self.assertNotIn("high_next", result)
        self.assertEqual(result.amplitude_threshold_q.iloc[0], 3.)

    @patch("risk_ai.inference._utc_now", return_value=pd.Timestamp("2024-07-03T18:00:00Z"))
    def test_insufficient_or_invalid_calendar_is_explicit(self, clock):
        for calendar in [self.calendar.iloc[:1], self.calendar.iloc[1:], pd.DataFrame()]:
            with self.subTest(rows=len(calendar)), self.assertRaises(CalendarCoverageError):
                predict_frame(self.frame, self.bundle, self.metadata, calendar=calendar)
        invalid = self.calendar.copy()
        invalid.loc[0, "close"] = "2024-07-03T12:00:00Z"
        with self.assertRaises(ValueError):
            session_pair("2024-07-03", invalid)

    def test_model_hash_is_computed_and_mismatches_are_rejected(self):
        model = Path(self.tmp.name) / "model.joblib"
        meta = model.with_suffix(".json")
        joblib.dump(self.bundle, model)
        meta.write_text(json.dumps({"features": FEATURES}), encoding="utf-8")
        _, metadata = load_bundle(model, meta)
        self.assertEqual(metadata["model_sha256"], hashlib.sha256(model.read_bytes()).hexdigest())
        for bad in [{"model_sha256": "0" * 64}, {"model_name": "different"}, {"amplitude_threshold_q": 9.}]:
            meta.write_text(json.dumps({"features": FEATURES, **bad}), encoding="utf-8")
            with self.subTest(metadata=bad), self.assertRaises(ValueError):
                load_bundle(model, meta)

    def test_prospective_boundaries_for_generation_and_archival(self):
        with patch("risk_ai.inference._utc_now", return_value=pd.Timestamp("2024-07-03T16:59:59Z")):
            with self.assertRaisesRegex(ValueError, "pas encore terminée"):
                self.issue(signal_kind="prospective")
        with patch("risk_ai.inference._utc_now", return_value=pd.Timestamp("2024-07-03T17:00:00Z")):
            generated = predict_frame(self.frame, self.bundle, self.metadata, calendar=self.calendar, signal_kind="prospective")
        # Valid generation cannot be archived for the first time at/after target open.
        with patch("risk_ai.inference._utc_now", return_value=pd.Timestamp("2024-07-05T13:30:00Z")):
            with self.assertRaisesRegex(ValueError, "déjà ouverte"):
                self.issue(signal_kind="prospective")
            with self.assertRaisesRegex(ValueError, "Archivage prospectif refusé"):
                archive_signals(generated, self.path, calendar=self.calendar)
        self.assertTrue(read_signals(self.path).empty)

    def test_retry_reuses_original_timestamps_even_after_open(self):
        with patch("risk_ai.inference._utc_now", return_value=pd.Timestamp("2024-07-03T18:00:00Z")):
            first = self.issue(signal_kind="prospective")
        with patch("risk_ai.inference._utc_now", return_value=pd.Timestamp("2024-07-08T22:00:00Z")):
            repeated = self.issue(signal_kind="prospective")
            automatic = self.issue()
            archived_again = archive_signals(first, self.path, calendar=self.calendar)
        assert_frame_equal(first, repeated)
        assert_frame_equal(first, automatic)
        assert_frame_equal(first, archived_again)
        self.assertEqual(len(read_signals(self.path)), 2)

    @patch("risk_ai.inference._utc_now", return_value=pd.Timestamp("2024-07-03T18:00:00Z"))
    def test_concurrent_retries_do_not_duplicate_signals(self, clock):
        with ThreadPoolExecutor(max_workers=2) as pool:
            a = pool.submit(self.issue, signal_kind="prospective")
            b = pool.submit(self.issue, signal_kind="prospective")
            assert_frame_equal(a.result(), b.result())
        self.assertEqual(len(read_signals(self.path)), 2)

    def test_crossing_open_during_calculation_or_commit_is_rejected(self):
        before, opening = pd.Timestamp("2024-07-05T13:29:59Z"), pd.Timestamp("2024-07-05T13:30:00Z")
        with patch("risk_ai.inference._utc_now", side_effect=[before, opening]):
            with self.assertRaisesRegex(ValueError, "pendant le calcul"):
                predict_frame(self.frame, self.bundle, self.metadata, calendar=self.calendar)
        with patch("risk_ai.inference._utc_now", return_value=before):
            generated = predict_frame(self.frame, self.bundle, self.metadata, calendar=self.calendar)
        with patch("risk_ai.inference._utc_now", side_effect=[before, before, opening]):
            with self.assertRaisesRegex(ValueError, "avant validation du lot"):
                archive_signals(generated, self.path, calendar=self.calendar)
        self.assertTrue(read_signals(self.path).empty)

    def test_changed_inputs_or_threshold_cannot_overwrite_original(self):
        with patch("risk_ai.inference._utc_now", return_value=pd.Timestamp("2024-07-03T18:00:00Z")):
            first = self.issue(signal_kind="prospective")
            self.frame.loc[0, "VIX"] += 1
            with self.assertRaisesRegex(ValueError, "Conflit"):
                self.issue(signal_kind="prospective")
            self.frame.loc[0, "VIX"] -= 1
            self.bundle["q"] = 9.
            with self.assertRaisesRegex(ValueError, "Conflit"):
                self.issue(signal_kind="prospective")
        stored = read_signals(self.path).sort_values("ticker").reset_index(drop=True)
        assert_frame_equal(first.sort_values("ticker").reset_index(drop=True), stored)
        with closing(sqlite3.connect(self.path)) as db:
            with self.assertRaises(sqlite3.IntegrityError):
                db.execute("UPDATE signals SET payload = '{}' ")

    @patch("risk_ai.inference._utc_now", return_value=pd.Timestamp("2024-07-08T22:00:00Z"))
    def test_historical_replay_has_real_generation_time_and_is_idempotent(self, clock):
        first = self.issue(signal_kind="historical_replay")
        self.assertTrue(first.signal_kind.eq("historical_replay").all())
        self.assertTrue(first.generated_at_utc.eq(clock.return_value).all())
        self.assertTrue((first.generated_at_utc > first.target_close_at_utc).all())
        assert_frame_equal(first, self.issue(signal_kind="historical_replay"))

    def test_outcomes_wait_until_close_use_recorded_q_and_preserve_signal(self):
        with patch("risk_ai.inference._utc_now", return_value=pd.Timestamp("2024-07-03T18:00:00Z")):
            self.issue(signal_kind="prospective")
        original = read_signals(self.path)
        with patch("risk_ai.inference._utc_now", return_value=pd.Timestamp("2024-07-05T19:59:59Z")):
            pending = associate_results(target_prices(), self.path, calendar=self.calendar)
            self.assertTrue(pending.result_status.eq("pending").all())
            self.assertNotIn("observed_class", pending)
        # Changing the live model's q must not affect outcomes for a frozen signal.
        self.bundle["q"] = 100.
        with patch("risk_ai.inference._utc_now", return_value=pd.Timestamp("2024-07-05T20:00:00Z")):
            results = associate_results(target_prices(), self.path, calendar=self.calendar).sort_values("ticker")
        self.assertEqual(results.observed_class.tolist(), [1, 0])
        self.assertAlmostEqual(results.observed_amplitude.iloc[0], 100 * 4 / 102)
        assert_frame_equal(original, read_signals(self.path))
        with patch("risk_ai.inference._utc_now", return_value=pd.Timestamp("2024-07-09T20:00:00Z")):
            again = associate_results(target_prices(), self.path, calendar=self.calendar).sort_values("ticker")
            assert_frame_equal(results, again)
            revised = target_prices()
            revised.loc[0, "high"] += 1
            with self.assertRaisesRegex(ValueError, "Conflit"):
                associate_results(revised, self.path, calendar=self.calendar)

    @patch("risk_ai.inference._utc_now", return_value=pd.Timestamp("2024-07-08T22:00:00Z"))
    def test_missing_quote_stays_pending_and_later_becomes_observed(self, clock):
        self.issue(signal_kind="historical_replay")
        partial = associate_results(target_prices().iloc[:1], self.path, calendar=self.calendar).sort_values("ticker")
        self.assertEqual(partial.result_status.tolist(), ["observed", "pending"])
        complete = associate_results(target_prices(), self.path, calendar=self.calendar)
        self.assertTrue(complete.result_status.eq("observed").all())

    @patch("risk_ai.inference._utc_now", return_value=pd.Timestamp("2024-07-03T18:00:00Z"))
    def test_transaction_rolls_back_batch_and_rejects_future_timestamp(self, clock):
        signals = predict_frame(self.frame, self.bundle, self.metadata, calendar=self.calendar)
        signals.loc[signals.index[-1], "generated_at_utc"] = pd.Timestamp("2024-07-03T19:00:00Z")
        with self.assertRaises(ValueError):
            archive_signals(signals, self.path, calendar=self.calendar)
        self.assertTrue(read_signals(self.path).empty)

    @patch("risk_ai.inference._utc_now", return_value=pd.Timestamp("2024-07-08T22:00:00Z"))
    def test_csv_preserves_legacy_and_new_contract_columns(self, clock):
        signals = self.issue(signal_kind="historical_replay")
        legacy = {"date", "ticker", "predicted_class", "high_amplitude_score", "amplitude_threshold_q"}
        self.assertTrue(legacy.issubset(signals.columns))
        exported = pd.read_csv(io.StringIO(signals.to_csv(index=False)))
        self.assertTrue(set(SIGNAL_FIELDS).issubset(exported.columns))
        self.assertEqual(exported.signal_id.tolist(), signals.signal_id.tolist())
        self.assertEqual(exported.model_sha256.tolist(), signals.model_sha256.tolist())
        self.assertEqual(exported.high_amplitude_score.tolist(), signals.high_amplitude_score.tolist())

    @patch("risk_ai.inference._utc_now", return_value=pd.Timestamp("2024-07-03T18:00:00Z"))
    def test_input_contract_rejects_bad_batches(self, clock):
        for change in ["date", "ticker", "nan", "multiple_dates", "hash", "version"]:
            frame, bundle, meta = fixtures()
            if change == "date":
                frame["date"] = pd.Timestamp("2024-07-04")
            elif change == "ticker":
                frame["ticker"] = "AAA"
            elif change == "nan":
                frame.loc[0, FEATURES[0]] = np.nan
            elif change == "multiple_dates":
                frame.loc[0, "date"] = pd.Timestamp("2024-07-05")
            elif change == "hash":
                meta.pop("model_sha256")
            else:
                bundle.pop("version")
            with self.subTest(change=change), self.assertRaises(ValueError):
                predict_frame(frame, bundle, meta, calendar=self.calendar)
