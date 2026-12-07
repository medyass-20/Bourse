"""Missing acceptance journeys: real frozen model + copied Parquet, never real writes.

Existing input/UI/calendar tests remain authoritative; do not duplicate them here.
The only model used is loaded from disk. No fit or training entry point is called.
"""
from contextlib import redirect_stdout
import hashlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

from risk_ai.__main__ import prepare_dataset
from risk_ai.config import (FEATURES, FOLDS, MARKET_PATH, MODELS_DIR, PRICES_PATH,
                            TEST_END_EXCLUSIVE, TEST_START)
from risk_ai.data_loader import load_sources
from risk_ai.inference import load_bundle, predict_frame
from risk_ai.modeling import select_model
from risk_ai.presentation import read_archive
from risk_ai.signals import SIGNAL_FIELDS, associate_results, issue_signals, main, read_signals
from risk_ai.validation import get_final_test_masks, get_walk_forward_splits


class ExperimentAcceptanceTests(unittest.TestCase):
    def test_all_four_folds_and_final_test_purge_crossing_targets(self):
        # Exercise all boundaries, not only fold_1 as in the existing leakage test.
        boundaries = sorted({date for _, _, start, end in FOLDS for date in (start, end)}
                            | {TEST_START, TEST_END_EXCLUSIVE})
        records = []
        for boundary in boundaries:
            day = pd.Timestamp(boundary)
            records.extend([(day - pd.Timedelta(days=2), day - pd.Timedelta(days=1)),
                            (day - pd.Timedelta(days=1), day),
                            (day, day + pd.Timedelta(days=1))])
        frame = pd.DataFrame(records, columns=["date", "target_date"]).drop_duplicates().reset_index(drop=True)
        splits = list(get_walk_forward_splits(frame))
        self.assertEqual(len(splits), 4)
        for (name, start_train, start, end), (actual_name, train, valid) in zip(FOLDS, splits):
            with self.subTest(fold=name):
                self.assertEqual(actual_name, name)
                self.assertTrue(train.any())
                self.assertTrue(valid.any())
                self.assertFalse((train & valid).any())
                self.assertTrue(frame.loc[train, "target_date"].lt(start).all())
                self.assertTrue(frame.loc[train, "date"].ge(start_train).all())
                self.assertTrue(frame.loc[valid, "date"].ge(start).all())
                self.assertTrue(frame.loc[valid, "date"].lt(end).all())
                self.assertTrue(frame.loc[valid, "target_date"].lt(end).all())
                crossing = frame.date.lt(start) & frame.target_date.ge(start)
                self.assertFalse(train[crossing].any())
                crossing_end = frame.date.lt(end) & frame.target_date.ge(end)
                self.assertFalse(valid[crossing_end].any())
        train, test = get_final_test_masks(frame)
        self.assertTrue(train.any() and test.any())
        self.assertFalse((train & test).any())
        self.assertTrue(frame.loc[train, "target_date"].lt(TEST_START).all())
        self.assertTrue(frame.loc[test, "date"].ge(TEST_START).all())
        self.assertTrue(frame.loc[test, "target_date"].lt(TEST_END_EXCLUSIVE).all())
        self.assertFalse(train[frame.target_date.ge(TEST_START)].any())
        self.assertFalse(test[frame.target_date.ge(TEST_END_EXCLUSIVE)].any())

    def test_model_selection_uses_weighted_validation_f1_not_accuracy(self):
        # Unweighted F1 and accuracy favour A; the specified weighted F1 favours B.
        rows = []
        for name, f1s, accuracy in [("A", [.95, .45, .45, .45], .99),
                                    ("B", [.50, .55, .55, .55], .60)]:
            for fold, n, f1 in zip([f[0] for f in FOLDS], [1, 9, 9, 9], f1s):
                rows.append({"model": name, "fold": fold, "n": n, "f1_macro": f1, "accuracy": accuracy})
        metrics = pd.DataFrame(rows)
        selected, summary = select_model(metrics)
        self.assertEqual(selected, "B")
        weighted_b = (.5 + 27 * .55) / 28
        self.assertAlmostEqual(summary.set_index("model").loc["B", "f1_macro_weighted"], weighted_b)
        self.assertEqual(summary.folds.tolist(), [4, 4])
        changed_accuracy = metrics.copy()
        changed_accuracy["accuracy"] = 1 - changed_accuracy.accuracy
        self.assertEqual(select_model(changed_accuracy)[0], selected)


@unittest.skipUnless(all(path.is_file() for path in [PRICES_PATH, MARKET_PATH,
    MODELS_DIR / "latest.joblib", MODELS_DIR / "latest.json"]), "Local frozen model and sources required")
class FrozenModelJourneyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        prices, market = load_sources(PRICES_PATH, MARKET_PATH)
        cls.day = pd.Timestamp("2026-11-20")
        cls.target = pd.Timestamp("2026-11-23")
        # Keep a complete warm-up and genuine post-J prices, on copied inputs only.
        start = cls.day - pd.Timedelta(days=180)
        cls.prices = prices.loc[prices.ticker.isin(["AAPL", "MSFT"]) & prices.date.ge(start)].copy()
        cls.market = market.loc[market.date.ge(start)].copy()
        cls.calendar = pd.DataFrame({"date": [cls.day, cls.target],
            "open": ["2026-11-20T14:30:00Z", "2026-11-23T14:30:00Z"],
            "close": ["2026-11-20T21:00:00Z", "2026-11-23T21:00:00Z"]})
        cls.bundle, cls.metadata = load_bundle()

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def source_pair(self, name, prices, market):
        folder = self.root / name
        folder.mkdir()
        pp, mp = folder / "prices.parquet", folder / "market.parquet"
        prices.to_parquet(pp, index=False)
        market.to_parquet(mp, index=False)
        return pp, mp

    def signal_rows(self, paths):
        prices, market = load_sources(*paths)
        dataset, _ = prepare_dataset(prices, market)
        rows = dataset.loc[dataset.date.eq(self.day)].sort_values("ticker").reset_index(drop=True)
        self.assertEqual(rows.ticker.tolist(), ["AAPL", "MSFT"])
        self.assertEqual(len(FEATURES), 22)
        self.assertTrue(np.isfinite(rows[FEATURES]).all(axis=None))
        return rows

    def assert_export_contract(self, exported, archived):
        expected = archived.sort_values("ticker").reset_index(drop=True)
        actual = exported.sort_values("ticker").reset_index(drop=True)
        self.assertTrue(set(SIGNAL_FIELDS).issubset(actual.columns))
        for field in ["date", "signal_date", "target_date"]:
            self.assertEqual(pd.to_datetime(actual[field]).tolist(), expected[field].tolist())
        for field in ["generated_at_utc", "archived_at_utc"]:
            self.assertEqual(pd.to_datetime(actual[field], utc=True).tolist(), expected[field].tolist())
        for field in ["ticker", "predicted_class", "signal_kind", "model_name", "model_version",
                      "model_sha256", "features_sha256", "signal_id", "high_amplitude_score",
                      "amplitude_threshold_q", "decision_threshold"]:
            self.assertEqual(actual[field].tolist(), expected[field].tolist(), field)
        self.assertEqual(set(actual.model_sha256), {hashlib.sha256((MODELS_DIR / "latest.joblib").read_bytes()).hexdigest()})

    def export_and_read(self, frame, name):
        path = self.root / name
        frame.to_csv(path, index=False)
        return pd.read_csv(path, float_precision="round_trip")

    @patch("risk_ai.inference._utc_now", return_value=pd.Timestamp("2026-11-20T22:00:00Z"))
    def test_parquet_to_22_features_to_frozen_model_score_is_causal(self, clock):
        original_paths = self.source_pair("original", self.prices, self.market)
        expected = self.signal_rows(original_paths)
        expected_pred = predict_frame(expected, self.bundle, self.metadata, calendar=self.calendar)
        # Affect OHLC amplitude itself, not only a common price scale which cancels in the label.
        modified_p, modified_m = self.prices.copy(), self.market.copy()
        future = modified_p.date.gt(self.day)
        self.assertTrue(future.any())
        modified_p.loc[future, "high"] *= 1.8
        modified_p.loc[future, "low"] *= .6
        modified_p.loc[future, ["open", "close"]] *= 1.1
        modified_p.loc[future, "volume"] *= 7
        modified_m.loc[modified_m.date.gt(self.day), ["sp500", "vix"]] *= 2
        changed = self.signal_rows(self.source_pair("changed_future", modified_p, modified_m))
        # Prove the perturbation really changed J+1, while leaving all 22 J inputs intact.
        self.assertTrue(changed.amplitude_next.gt(expected.amplitude_next).all())
        assert_frame_equal(expected[FEATURES], changed[FEATURES], check_exact=True)
        assert_frame_equal(expected_pred, predict_frame(changed, self.bundle, self.metadata,
                                                       calendar=self.calendar), check_exact=True)
        truncated = self.signal_rows(self.source_pair("no_future", self.prices[self.prices.date.le(self.day)],
                                                       self.market[self.market.date.le(self.day)]))
        self.assertTrue(truncated.amplitude_next.isna().all())
        assert_frame_equal(expected[FEATURES], truncated[FEATURES], check_exact=True)
        assert_frame_equal(expected_pred, predict_frame(truncated, self.bundle, self.metadata,
                                                       calendar=self.calendar), check_exact=True)

    def test_archived_signal_export_waits_for_both_target_close_and_quotes(self):
        rows = self.signal_rows(self.source_pair("source", self.prices, self.market))
        archive = self.root / "prospective.sqlite3"
        with patch("risk_ai.inference._utc_now", return_value=pd.Timestamp("2026-11-20T22:00:00Z")):
            issued = issue_signals(rows, self.bundle, self.metadata, archive_path=archive,
                                   calendar=self.calendar, signal_kind="prospective")
        original = read_signals(archive)
        self.assert_export_contract(self.export_and_read(issued, "signal.csv"), issued)
        # A visible source quote alone does not establish that the target session is complete.
        with patch("risk_ai.inference._utc_now", return_value=pd.Timestamp("2026-11-23T20:59:59Z")):
            pending = associate_results(self.prices, archive, calendar=self.calendar)
            self.assertTrue(pending.result_status.eq("pending").all())
            self.assertNotIn("observed_class", self.export_and_read(pending, "before_close.csv"))
        # Conversely a closed target without its quotes must still remain unobserved.
        with patch("risk_ai.inference._utc_now", return_value=pd.Timestamp("2026-11-23T21:00:00Z")):
            no_quotes = associate_results(self.prices[self.prices.date.le(self.day)], archive, calendar=self.calendar)
            self.assertTrue(no_quotes.result_status.eq("pending").all())
            self.assertNotIn("observed_class", self.export_and_read(no_quotes, "closed_without_quotes.csv"))
            partial_prices = self.prices.loc[~(self.prices.ticker.eq("MSFT") & self.prices.date.eq(self.target))]
            partial = associate_results(partial_prices, archive, calendar=self.calendar).set_index("ticker")
            self.assertEqual(partial.loc["AAPL", "result_status"], "observed")
            self.assertEqual(partial.loc["MSFT", "result_status"], "pending")
            self.assertTrue(pd.isna(partial.loc["MSFT", "observed_class"]))
            complete = associate_results(self.prices, archive, calendar=self.calendar)
        self.assertTrue(complete.result_status.eq("observed").all())
        exported = self.export_and_read(read_archive(archive), "observed.csv")
        self.assert_export_contract(exported, issued)
        quotes = self.prices[self.prices.date.eq(self.target)].set_index("ticker")
        for _, row in exported.iterrows():
            quote = quotes.loc[row.ticker]
            amplitude = 100 * (quote.high - quote.low) / quote.close
            self.assertAlmostEqual(row.observed_amplitude, amplitude)
            self.assertEqual(row.observed_class, int(amplitude >= row.amplitude_threshold_q))
        assert_frame_equal(original, read_signals(archive), check_exact=True)

    def test_historical_replay_cli_roundtrip_preserves_full_export_and_original_archive(self):
        pp, mp = self.source_pair("source", self.prices, self.market)
        calendar = self.root / "calendar.csv"
        self.calendar.to_csv(calendar, index=False)
        archive, export = self.root / "replay.sqlite3", self.root / "replay.csv"
        args = ["--signal-date", str(self.day.date()), "--kind", "historical_replay", "--tickers", "AAPL", "MSFT",
                "--prices", str(pp), "--market", str(mp), "--calendar", str(calendar),
                "--archive", str(archive), "--export", str(export), "--with-results"]
        with patch("risk_ai.inference._utc_now", return_value=pd.Timestamp("2026-11-24T22:00:00Z")), redirect_stdout(io.StringIO()):
            self.assertEqual(main(args), 0)
        records = read_archive(archive)
        output = pd.read_csv(export, float_precision="round_trip")
        self.assertEqual(len(records), 2)
        self.assertTrue(records.signal_kind.eq("historical_replay").all())
        self.assertTrue(records.generated_at_utc.gt(records.target_close_at_utc).all())
        self.assertTrue(records.result_status.eq("observed").all())
        self.assert_export_contract(output, records)
        digest = hashlib.sha256(archive.read_bytes()).hexdigest()
        with patch("risk_ai.inference._utc_now", return_value=pd.Timestamp("2026-11-25T22:00:00Z")), redirect_stdout(io.StringIO()):
            self.assertEqual(main(args), 0)
        assert_frame_equal(records, read_archive(archive), check_exact=True)
        assert_frame_equal(output, pd.read_csv(export, float_precision="round_trip"), check_exact=True)
        self.assertEqual(digest, hashlib.sha256(archive.read_bytes()).hexdigest())
