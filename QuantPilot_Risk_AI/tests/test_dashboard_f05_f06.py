"""F05/F06 UI acceptance checks, without modifying real archives or model artifacts."""
from contextlib import contextmanager
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd
from pandas.testing import assert_frame_equal

from risk_ai.config import DATASET_PATH, MODELS_DIR, PROJECT_DIR, REPORTS_DIR
from risk_ai.presentation import action_history, filter_signals, legacy_replay_signals, read_archive, signal_table
from risk_ai.home import market_snapshot


def example_signals():
    # Deliberately use two distinct thresholds, so the UI cannot confuse q and score cutoff.
    return pd.DataFrame({"date": pd.to_datetime(["2026-11-27"] * 2),
        "signal_date": pd.to_datetime(["2026-11-27"] * 2), "target_date": pd.to_datetime(["2026-11-30"] * 2),
        "ticker": ["AAPL", "MSFT"], "predicted_class": [0, 1], "high_amplitude_score": [.23, .87],
        "amplitude_threshold_q": [2.3964] * 2, "decision_threshold": [.6] * 2,
        "signal_kind": ["historical_replay", "prospective"], "model_name": ["fixture"] * 2,
        "model_version": ["test-3"] * 2, "model_sha256": ["a" * 64] * 2,
        "generated_at_utc": pd.to_datetime(["2026-11-27T22:00:00Z"] * 2),
        "archived_at_utc": pd.to_datetime(["2026-11-27T22:00:01Z"] * 2), "signal_id": ["fixture-a", "fixture-b"]})


class PresentationTests(unittest.TestCase):
    def test_table_keeps_class_one_score_for_both_predictions(self):
        signals = example_signals()
        before = signals.copy(deep=True)
        snapshot = pd.DataFrame({"ticker": ["AAPL", "MSFT"], "close": [100., 200.], "trend": [[98., 100.], [198., 200.]]})
        table = signal_table(signals, snapshot)
        self.assertEqual(table.high_amplitude_score_pct.tolist(), [23., 87.])
        self.assertEqual(table.predicted_label.tolist(), ["Amplitude normale", "Amplitude élevée"])
        self.assertEqual(table.signal_status.tolist(), ["Rejeu historique", "Prospectif"])
        self.assertNotIn("target_price", table)
        self.assertNotIn("confidence", table)
        assert_frame_equal(signals, before)

    def test_history_is_cut_at_signal_date_even_when_future_exists(self):
        data = pd.DataFrame({"date": pd.to_datetime(["2026-11-26", "2026-11-27", "2026-11-30"]),
                             "ticker": ["AAPL"] * 3, "VIX": [10., 20., 9999.]})
        history = action_history(data, "AAPL", "2026-11-27")
        self.assertEqual(history.VIX.tolist(), [10., 20.])
        self.assertEqual(history.date.max(), pd.Timestamp("2026-11-27"))

    def test_filters_apply_ticker_and_class_together_including_class_zero(self):
        signals = example_signals()
        self.assertEqual(filter_signals(signals, [], [0]).ticker.tolist(), ["AAPL"])
        self.assertEqual(filter_signals(signals, ["MSFT"], [1]).ticker.tolist(), ["MSFT"])
        self.assertTrue(filter_signals(signals, ["AAPL"], [1]).empty)

    def test_old_report_metadata_is_not_invented_from_latest(self):
        report = pd.DataFrame({"date": ["2026-11-20"], "target_date": ["2026-11-23"], "ticker": ["AAPL"],
            "q": [2.1], "y_pred": [0], "score_high_amplitude": [.23], "observed_class": [1], "amplitude_next": [3.]})
        adapted = legacy_replay_signals(report)
        self.assertEqual(adapted.high_amplitude_score.iloc[0], .23)
        self.assertEqual(adapted.amplitude_threshold_q.iloc[0], 2.1)
        self.assertTrue(pd.isna(adapted.decision_threshold.iloc[0]))
        self.assertNotIn("model_sha256", adapted)


@unittest.skipUnless(DATASET_PATH.is_file() and (MODELS_DIR / "latest.joblib").is_file(), "Local artifacts required")
class DashboardAcceptanceTests(unittest.TestCase):
    @contextmanager
    def app_context(self, synthetic=False):
        import streamlit as st
        from streamlit.testing.v1 import AppTest
        captures = []
        original = st.download_button

        def capture(*args, **kwargs):
            value = kwargs.get("data", args[1] if len(args) > 1 else None)
            captures.append(pd.read_csv(io.BytesIO(value) if isinstance(value, bytes) else io.StringIO(value)))
            return original(*args, **kwargs)

        with tempfile.TemporaryDirectory() as tmp, \
                patch("risk_ai.signals.DEFAULT_ARCHIVE_PATH", Path(tmp) / "signals.sqlite3"), \
                patch("streamlit.download_button", side_effect=capture):
            if synthetic:
                prices = pd.read_parquet(PROJECT_DIR.parent / "data/processed/prices.parquet")
                snapshot, closes = market_snapshot(prices, "2026-11-27")
                context = {"signals": example_signals(), "snapshot": snapshot, "quote_date": pd.Timestamp("2026-11-27"),
                    "latest_closed": pd.Timestamp("2026-11-27"), "expected_target": pd.Timestamp("2026-11-30"),
                    "data": pd.read_parquet(DATASET_PATH), "signal_snapshot": snapshot, "signal_closes": closes,
                    "reports": REPORTS_DIR}
                with patch("risk_ai.home.home_context", return_value=context):
                    app = AppTest.from_file(str(PROJECT_DIR / "app.py"), default_timeout=30)
                    app.session_state["home_mode"] = "Rejeu historique"
                    yield app, captures
            else:
                yield AppTest.from_file(str(PROJECT_DIR / "app.py"), default_timeout=30), captures

    def assert_clean(self, app):
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(len(app.error), 0)

    def metric(self, app, label):
        return next(m.value for m in reversed(list(app.metric)) if m.label == label)

    def test_normal_and_high_action_sheets_dates_thresholds_and_filters(self):
        with self.app_context(synthetic=True) as (app, captures):
            app.run()
            self.assert_clean(app)
            self.assertEqual(self.metric(app, "Classe prédite"), "Amplitude normale")
            self.assertEqual(self.metric(app, "Score « Amplitude élevée »"), "23.0 %")
            self.assertEqual(self.metric(app, "Données utilisées (J)"), "27/11/2026")
            self.assertEqual(self.metric(app, "Séance cible (J+1)"), "30/11/2026")
            self.assertEqual(self.metric(app, "Seuil d’amplitude q"), "2.3964 %")
            self.assertEqual(self.metric(app, "Seuil de décision du score"), "60.0 %")
            score_help = next(metric.proto.help for metric in app.metric
                              if metric.label == "Score « Amplitude élevée »")
            self.assertIn("non calibrée", score_help)
            self.assertIn("sens de variation", score_help)
            self.assertTrue(any("Statut : Rejeu historique" in x.value for x in app.markdown))
            table = app.dataframe[0].value
            self.assertEqual(table.set_index("ticker").loc["AAPL", "high_amplitude_score_pct"], 23.)
            self.assertNotIn("target_price", table)
            self.assertEqual(json.loads(app.dataframe[0].proto.columns)["close"]["label"], "Clôture ajustée utilisée")
            app.selectbox(key="current_action").set_value("MSFT").run()
            self.assert_clean(app)
            self.assertEqual(self.metric(app, "Classe prédite"), "Amplitude élevée")
            self.assertEqual(self.metric(app, "Score « Amplitude élevée »"), "87.0 %")
            self.assertTrue(any("Statut : Prospectif" in x.value for x in app.markdown))
            app.multiselect(key="current_classes").set_value([0]).run()
            self.assert_clean(app)
            self.assertEqual(app.dataframe[0].value.ticker.tolist(), ["AAPL"])
            self.assertEqual(captures[-1].ticker.tolist(), ["AAPL"])
            self.assertEqual(captures[-1].high_amplitude_score.iloc[0], .23)
            app.multiselect(key="current_tickers").set_value(["MSFT"]).run()
            self.assert_clean(app)
            self.assertTrue(app.dataframe[0].value.empty)
            self.assertTrue(captures[-1].empty)
            app.multiselect(key="current_classes").set_value([1]).run()
            self.assert_clean(app)
            self.assertEqual(captures[-1].ticker.tolist(), ["MSFT"])

    def test_existing_archived_replay_sheet_and_export_are_read_only(self):
        archive = REPORTS_DIR / "step2_example" / "signals.sqlite3"
        if not archive.is_file():
            self.skipTest("Step 2 example archive not installed")
        digest = hashlib.sha256(archive.read_bytes()).hexdigest()
        original = read_archive(archive).set_index("ticker")
        with self.app_context() as (app, captures):
            app.run()
            app.selectbox(key="dashboard_view").set_value("Signaux archivés").run()
            next(box for box in app.selectbox if box.label == "Archive").set_value("Exemple archivé AAPL / MSFT").run()
            self.assert_clean(app)
            self.assertEqual(self.metric(app, "Données utilisées (J)"), "20/11/2026")
            self.assertEqual(self.metric(app, "Séance cible (J+1)"), "23/11/2026")
            self.assertTrue(any("Statut : Rejeu historique" in x.value for x in app.markdown))
            for ticker in ["AAPL", "MSFT"]:
                app.selectbox(key="archive_action").set_value(ticker).run()
                row = original.loc[ticker]
                self.assertEqual(self.metric(app, "Score « Amplitude élevée »"), f"{row.high_amplitude_score * 100:.1f} %")
                self.assertEqual(self.metric(app, "Seuil d’amplitude q"), f"{row.amplitude_threshold_q:.4f} %")
                self.assertEqual(self.metric(app, "Seuil de décision du score"), "50.0 %")
                recent = app.dataframe[-1].value
                self.assertLessEqual(recent.index.max(), pd.Timestamp("2026-11-20"))
            exported = captures[-1].set_index("ticker")
            self.assertEqual(set(exported.index), {"AAPL", "MSFT"})
            self.assertEqual(exported.loc["MSFT", "signal_id"], original.loc["MSFT", "signal_id"])
            self.assertEqual(exported.loc["AAPL", "generated_at_utc"], str(original.loc["AAPL", "generated_at_utc"]))
        self.assertEqual(digest, hashlib.sha256(archive.read_bytes()).hexdigest())

    def test_legacy_replay_export_and_fiche_survive_filter_reruns(self):
        with self.app_context() as (app, captures):
            app.run()
            app.selectbox(key="dashboard_view").set_value("Rejeu hors échantillon").run()
            next(button for button in app.button if button.label == "Rejouer cette séance").click().run()
            self.assert_clean(app)
            self.assertIn("observed_class", captures[-1])
            self.assertIn("observed_label", captures[-1])
            self.assertEqual(self.metric(app, "Seuil de décision du score"), "Non archivé")
            exported = captures[-1]
            ticker = exported.ticker.iloc[0]
            app.multiselect(key="replay_tickers").set_value([ticker]).run()
            self.assert_clean(app)
            self.assertEqual(captures[-1].ticker.tolist(), [ticker])
            self.assertEqual(self.metric(app, "Données utilisées (J)"), pd.Timestamp(exported.date.iloc[0]).strftime("%d/%m/%Y"))
            self.assertEqual(captures[-1].q.iloc[0], exported.q.iloc[0])
            self.assertEqual(captures[-1].high_amplitude_score.iloc[0], exported.high_amplitude_score.iloc[0])
