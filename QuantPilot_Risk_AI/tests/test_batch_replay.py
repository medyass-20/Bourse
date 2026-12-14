"""NYSE target selection, causal batch replay, safe model choice and immutable retries."""
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

from risk_ai.batch_replay import (choose_candidate, replay_targets, signal_session, target_sessions)
from risk_ai.config import FEATURES, REPORTS_DIR
from risk_ai.features import build_features
from risk_ai.presentation import read_archive


def fixtures():
    dates = pd.DatetimeIndex(target_sessions("2024-01-02", "2024-07-10"))
    i = np.arange(len(dates))
    close = 100 * np.exp(i * .001 + .01 * np.sin(i))
    prices = pd.concat([pd.DataFrame({"date": dates, "ticker": ticker, "open": close * 1.001,
        "high": close * 1.02, "low": close * .99, "close": close, "volume": 1000 + i})
        for ticker in ["AAA", "BBB"]], ignore_index=True)
    market = pd.DataFrame({"date": dates, "sp500": 4000 + i * 2 + np.sin(i), "vix": 18 + .01 * i})
    candidates = []
    for stem, cutoff, q, sha in [("latest", "2024-07-05", 3., "a"), ("evaluation", "2024-01-02", 2.5, "b")]:
        bundle = {"features": FEATURES, "model_name": "majority", "model": {"class": 1},
                  "q": q, "decision_threshold": .5, "version": "test"}
        metadata = {"features": FEATURES, "training_end": cutoff, "last_target_date": cutoff, "model_sha256": sha * 64}
        candidates.append({"artifact": stem, "bundle": bundle, "metadata": metadata, "cutoff": pd.Timestamp(cutoff)})
    return prices, market, candidates


class CalendarReplayTests(unittest.TestCase):
    def test_monday_holiday_early_close_and_inclusive_range(self):
        self.assertEqual(signal_session("2026-11-23")[0], pd.Timestamp("2026-11-20"))
        day, pair = signal_session("2026-11-27")
        self.assertEqual(day, pd.Timestamp("2026-11-25"))
        self.assertEqual(pair["target_close_at_utc"], pd.Timestamp("2026-11-27T18:00:00Z"))
        self.assertEqual(target_sessions("2026-11-25", "2026-11-30"),
                         list(pd.to_datetime(["2026-11-25", "2026-11-27", "2026-11-30"])))
        self.assertEqual(target_sessions("2026-11-21", "2026-11-22"), [])
        with self.assertRaisesRegex(ValueError, "séance NYSE"):
            signal_session("2026-11-26")
        with self.assertRaisesRegex(ValueError, "fin de plage"):
            target_sessions("2026-11-23", "2026-11-20")

    def test_final_falls_back_to_evaluation_and_rejects_training_on_target(self):
        _, _, candidates = fixtures()
        self.assertEqual(choose_candidate(candidates, pd.Timestamp("2024-07-03"), pd.Timestamp("2024-07-05"))["artifact"], "evaluation")
        self.assertEqual(choose_candidate(candidates, pd.Timestamp("2024-07-05"), pd.Timestamp("2024-07-08"))["artifact"], "latest")
        with self.assertRaisesRegex(ValueError, "Aucun modèle admissible"):
            choose_candidate(candidates, pd.Timestamp("2023-12-29"), pd.Timestamp("2024-01-02"))


@patch("risk_ai.inference._utc_now", return_value=pd.Timestamp("2024-07-10T22:00:00Z"))
class BatchReplayTests(unittest.TestCase):
    def test_cached_multi_session_inputs_match_independent_prefixes(self, clock):
        prices, market, candidates = fixtures()
        targets = list(pd.to_datetime(["2024-07-05", "2024-07-08", "2024-07-09"]))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "batch.sqlite3"
            replay_targets(prices, market, targets, candidates, path)
            batch = read_archive(path)
            for target in targets:
                single_path = Path(tmp) / f"single_{target:%Y%m%d}.sqlite3"
                replay_targets(prices, market, [target], candidates, single_path)
                cols = ["signal_id", "high_amplitude_score", "features_sha256", "predicted_class"]
                assert_frame_equal(batch.loc[batch.target_date.eq(target), cols].reset_index(drop=True),
                                   read_archive(single_path)[cols].reset_index(drop=True))
            # Perturb the later rows included in the shared cache, not just target columns.
            changed = prices.copy()
            changed.loc[changed.date.gt(pd.Timestamp("2024-07-03")), "high"] *= 2
            second = Path(tmp) / "changed.sqlite3"
            replay_targets(changed, market, targets, candidates, second)
            after = read_archive(second)
            assert_frame_equal(batch.loc[batch.target_date.eq(targets[0]), cols].reset_index(drop=True),
                               after.loc[after.target_date.eq(targets[0]), cols].reset_index(drop=True))

    def test_recent_snapshot_extends_coverage_without_merging_prices(self, clock):
        prices, market, candidates = fixtures()
        cutoff = pd.Timestamp("2024-07-05")
        recent = prices.copy()
        recent[["open", "high", "low", "close"]] *= 1.03
        with tempfile.TemporaryDirectory() as tmp:
            reports = replay_targets(prices[prices.date.le(cutoff)], market[market.date.le(cutoff)],
                ["2024-07-05", "2024-07-08", "2024-07-09"], candidates, Path(tmp) / "signals.sqlite3",
                additional_sources=[{"name": "Recent", "prices": recent, "market": market}])
            self.assertEqual([r["source"] for r in reports], ["Sources principales", "Recent", "Recent"])
            self.assertTrue(all(r["observed"] == 2 for r in reports))

    def test_assessment_does_not_issue_or_associate_signals(self, clock):
        prices, market, candidates = fixtures()
        with tempfile.TemporaryDirectory() as tmp, \
                patch("risk_ai.batch_replay.issue_signals", side_effect=AssertionError("assessment only")), \
                patch("risk_ai.batch_replay.associate_results", side_effect=AssertionError("assessment only")):
            archive = Path(tmp) / "absent.sqlite3"
            reports = replay_targets(prices, market, ["2024-07-05", "2024-07-12"], candidates, archive, assess_only=True)
            self.assertEqual([r["status"] for r in reports], ["eligible", "unavailable"])
            self.assertFalse(archive.exists())

    def test_three_targets_retry_preserves_ids_times_and_original_q(self, clock):
        prices, market, candidates = fixtures()
        targets = ["2024-07-05", "2024-07-08", "2024-07-09"]
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / "batch.sqlite3"
            reports = replay_targets(prices, market, targets, candidates, archive)
            self.assertEqual([r["model_artifact"] for r in reports], ["evaluation", "latest", "latest"])
            self.assertTrue(all(r["status"] == "archived" and r["observed"] == 2 for r in reports))
            first = read_archive(archive)
            digest = hashlib.sha256(archive.read_bytes()).hexdigest()
            replay_targets(prices, market, targets + targets[:1], candidates, archive)
            second = read_archive(archive)
            assert_frame_equal(first, second)
            self.assertEqual(len(second), 6)
            self.assertEqual(digest, hashlib.sha256(archive.read_bytes()).hexdigest())
            self.assertTrue(second.observed_class.eq((second.observed_amplitude >= second.amplitude_threshold_q).astype(int)).all())
            self.assertEqual(set(second.signal_kind), {"historical_replay"})

    def test_future_changes_cannot_change_features_or_scores_at_J(self, clock):
        prices, market, candidates = fixtures()
        day = pd.Timestamp("2024-07-03")
        future_p, future_m = prices.copy(), market.copy()
        future_p.loc[future_p.date.gt(day), "high"] *= 2
        future_p.loc[future_p.date.gt(day), "volume"] *= 9
        future_m.loc[future_m.date.gt(day), ["sp500", "vix"]] *= 2
        prefixes = []

        def build(p, m):
            prefixes.append((p.date.max(), m.date.max()))
            return build_features(p, m)

        with tempfile.TemporaryDirectory() as tmp, patch("risk_ai.batch_replay.build_features", side_effect=build):
            left, right = Path(tmp) / "a.sqlite3", Path(tmp) / "b.sqlite3"
            replay_targets(prices, market, ["2024-07-05"], candidates, left)
            replay_targets(future_p, future_m, ["2024-07-05"], candidates, right)
            cols = ["signal_id", "high_amplitude_score", "features_sha256", "predicted_class"]
            assert_frame_equal(read_archive(left)[cols], read_archive(right)[cols])
            self.assertEqual(prefixes, [(day, day), (day, day)])

    def test_missing_target_quote_stays_pending_then_observes(self, clock):
        prices, market, candidates = fixtures()
        target = pd.Timestamp("2024-07-05")
        missing = prices.loc[~(prices.date.eq(target) & prices.ticker.eq("BBB"))]
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / "batch.sqlite3"
            replay_targets(missing, market, [target], candidates, archive)
            original = read_archive(archive)
            self.assertEqual(original.result_status.value_counts().to_dict(), {"observed": 1, "pending": 1})
            replay_targets(prices, market, [target], candidates, archive)
            result = read_archive(archive)
            self.assertTrue(result.result_status.eq("observed").all())
            assert_frame_equal(original[["signal_id", "generated_at_utc", "archived_at_utc"]],
                               result[["signal_id", "generated_at_utc", "archived_at_utc"]])

    def test_target_close_is_required_even_with_quotes(self, clock):
        prices, market, candidates = fixtures()
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / "batch.sqlite3"
            clock.return_value = pd.Timestamp("2024-07-05T19:59:59Z")
            reports = replay_targets(prices, market, ["2024-07-05"], candidates, archive)
            self.assertEqual(reports[0]["pending"], 2)

    def test_unavailable_dates_explain_reason_without_creating_signal(self, clock):
        prices, market, candidates = fixtures()
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / "batch.sqlite3"
            report = replay_targets(prices, market, ["2024-01-02"], candidates, archive)[0]
            self.assertEqual(report["status"], "unavailable")
            self.assertIn("Aucun modèle admissible", report["reason"])
            report = replay_targets(prices, market, ["2024-07-12"], candidates, archive)[0]
            self.assertIn("n'est pas encore clôturée", report["reason"])
            self.assertFalse(archive.exists())
        with self.assertRaisesRegex(ValueError, "archives existantes protégées"):
            replay_targets(prices, market, ["2024-07-05"], candidates, REPORTS_DIR / "step6_final/demo/signals.sqlite3")
