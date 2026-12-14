"""Read-only comparison of original archived forecasts and their recorded outcomes."""
from contextlib import ExitStack, closing, contextmanager
import hashlib
import io
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

from risk_ai.config import PROJECT_DIR, REPORTS_DIR
from risk_ai.presentation import read_archive
from risk_ai.comparison import (comparison_confusion, comparison_rows, comparison_summary,
                               filter_comparisons, merge_comparison_archives)


def sample_signals():
    return pd.DataFrame({
        "signal_id": ["a", "b", "c", "d", "e"],
        "signal_date": pd.to_datetime(["2026-11-20"] * 4 + ["2026-12-04"]),
        "target_date": pd.to_datetime(["2026-11-23"] * 4 + ["2026-12-07"]),
        "ticker": ["A", "B", "C", "D", "E"],
        "predicted_class": [0, 1, 0, 1, 0],
        "high_amplitude_score": [.23, .87, .3, .8, .1],
        "signal_kind": ["historical_replay"] * 4 + ["prospective"],
        "model_sha256": ["1" * 64] * 5,
        "amplitude_threshold_q": [2.] * 5,
        "result_status": ["observed"] * 4 + ["pending"],
        "observed_class": [0, 1, 1, 0, float("nan")],
        "observed_amplitude": [1., 3., 4., 1.5, float("nan")],
    })


class ComparisonTests(unittest.TestCase):
    def test_statuses_score_and_denominator_exclude_pending(self):
        rows = comparison_rows(sample_signals())
        by_id = rows.set_index("signal_id")
        self.assertEqual(by_id.comparison_status.to_dict(),
                         {"a": "Correcte", "b": "Correcte", "c": "Incorrecte", "d": "Incorrecte", "e": "En attente"})
        self.assertEqual(by_id.loc["a", "high_amplitude_score_pct"], 23.)
        self.assertEqual(by_id.loc["a", "amplitude_threshold_q"], 2.)
        self.assertTrue(pd.isna(by_id.loc["e", "observed_label"]))
        self.assertEqual(comparison_summary(rows), {"sessions": 2, "signals": 5, "correct": 2,
            "incorrect": 2, "pending": 1, "evaluated": 4, "accuracy": .5})
        self.assertEqual(comparison_confusion(rows).to_numpy().tolist(), [[1, 1], [1, 1]])

    def test_filters_combine_target_ticker_kind_and_model(self):
        rows = comparison_rows(sample_signals())
        filtered = filter_comparisons(rows, [pd.Timestamp("2026-11-23")], ["A", "C"],
                                      ["historical_replay"], ["1" * 64])
        self.assertEqual(set(filtered.ticker), {"A", "C"})
        self.assertTrue(filter_comparisons(rows, tickers=["A"], kinds=["prospective"]).empty)
        self.assertTrue(filter_comparisons(rows, models=["2" * 64]).empty)

    def test_pending_only_and_empty_selection_have_no_accuracy(self):
        signals = sample_signals().iloc[-1:].drop(columns=["observed_class", "observed_amplitude"])
        rows = comparison_rows(signals)
        for subset, pending in [(rows, 1), (rows.iloc[:0], 0)]:
            summary = comparison_summary(subset)
            self.assertIsNone(summary["accuracy"])
            self.assertEqual(summary["evaluated"], 0)
            self.assertEqual(summary["pending"], pending)
            self.assertEqual(comparison_confusion(subset).to_numpy().tolist(), [[0, 0], [0, 0]])

    def test_duplicate_prefers_observed_copy_and_its_archive_source(self):
        observed = sample_signals().iloc[:1].assign(archive_source="Suivi quotidien")
        pending = observed.assign(result_status="pending", archive_source="Copie historique")
        combined = merge_comparison_archives([pending, observed])
        self.assertEqual(combined.signal_id.tolist(), ["a"])
        self.assertEqual(combined.comparison_status.tolist(), ["Correcte"])
        self.assertEqual(combined.archive_source.tolist(), ["Suivi quotidien"])

    def test_archive_left_join_uses_signal_id_and_preserves_pending_read_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "archive.sqlite3"
            with closing(sqlite3.connect(path)) as db, db:
                db.executescript("CREATE TABLE signals(signal_id TEXT PRIMARY KEY, payload TEXT, archived_at_utc TEXT);"
                                 "CREATE TABLE outcomes(signal_id TEXT PRIMARY KEY, payload TEXT);")
                for key, ticker in [("first", "A"), ("second", "B"), ("third", "C")]:
                    payload = {"date": "2026-11-20", "signal_date": "2026-11-20", "target_date": "2026-11-23",
                        "ticker": ticker, "predicted_class": 1, "high_amplitude_score": .8,
                        "amplitude_threshold_q": 2., "signal_kind": "historical_replay"}
                    db.execute("INSERT INTO signals VALUES(?,?,?)", (key, json.dumps(payload), "2026-12-07T10:00:00Z"))
                for key, amplitude in [("second", 1.), ("first", 3.)]:
                    db.execute("INSERT INTO outcomes VALUES(?,?)", (key, json.dumps({
                        "observed_class": int(amplitude >= 2.), "observed_amplitude": amplitude})))
            before = hashlib.sha256(path.read_bytes()).hexdigest()
            rows = comparison_rows(read_archive(path)).set_index("ticker")
            self.assertEqual(rows.loc["A", "comparison_status"], "Correcte")
            self.assertEqual(rows.loc["B", "comparison_status"], "Incorrecte")
            self.assertEqual(rows.loc["C", "comparison_status"], "En attente")
            self.assertEqual(before, hashlib.sha256(path.read_bytes()).hexdigest())
            self.assertFalse(path.with_name(path.name + "-journal").exists())


@unittest.skipUnless((REPORTS_DIR / "step6_final/demo/signals.sqlite3").is_file()
                    and (REPORTS_DIR / "step6_final/prospective/signals.sqlite3").is_file(),
                    "Historical and prospective demo archives required")
class ComparisonViewTests(unittest.TestCase):
    @contextmanager
    def app_context(self, daily_archive=None):
        from streamlit.testing.v1 import AppTest
        protected = list(PROJECT_DIR.rglob("*.sqlite3"))
        before = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in protected}
        with ExitStack() as stack, tempfile.TemporaryDirectory() as tmp:
            # The comparison screen must run even with no dataset or model installed.
            profile = Path(tmp) / "runtime.json"
            profile.write_text(json.dumps({"dataset": "absent.parquet", "prices": "absent_prices.parquet",
                                           "models": "absent_models", "archive": str(daily_archive or "absent.sqlite3"),
                                           "daily_followup": daily_archive is not None}), encoding="utf-8")
            import os
            stack.enter_context(patch.dict(os.environ, {"QUANTPILOT_RUNTIME_CONFIG": str(profile)}))
            # An in-memory copy without outcomes keeps the pending scenario deterministic
            # even after the real prospective archive eventually receives its results.
            pending_rows = read_archive(REPORTS_DIR / "step6_final/prospective/signals.sqlite3").drop(
                columns=["observed_class", "observed_amplitude"], errors="ignore")
            pending_rows["result_status"] = "pending"
            original_reader = read_archive

            def reader(path):
                if Path(path).resolve() == (REPORTS_DIR / "step6_final/prospective/signals.sqlite3").resolve():
                    return pending_rows.copy()
                return original_reader(path)

            stack.enter_context(patch("risk_ai.presentation.read_archive", side_effect=reader))
            for target in ["risk_ai.signals.issue_signals", "risk_ai.signals.associate_results",
                           "risk_ai.inference.load_bundle", "risk_ai.modeling.fit_final_models",
                           "risk_ai.modeling.run_walk_forward", "src.ingestion.fetch_prices", "src.ingestion.fetch_market",
                           "risk_ai.batch_replay.replay_targets"]:
                stack.enter_context(patch(target, side_effect=AssertionError("Read-only screen: " + target)))
            app = AppTest.from_file(str(PROJECT_DIR / "app.py"), default_timeout=30)
            app.session_state["dashboard_view"] = "Prévisions vs résultats observés"
            # Keep existing demo regressions independent of the new default year archive.
            if daily_archive is None:
                app.session_state["comparison_sources"] = ["Démo historique — nouveau modèle", "Suivi prospectif — nouveau modèle"]
                app.session_state["comparison_date_mode"] = "Plusieurs séances"
            yield app.run()
        self.assertEqual(before, {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in protected})

    def assert_clean(self, app):
        self.assertFalse(app.exception)
        self.assertFalse(app.error)

    def metric(self, app, label):
        return next(m.value for m in app.metric if m.label == label)

    def test_daily_and_historical_archives_share_day_month_year_filters_and_csv(self):
        import streamlit as st

        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / "daily_signals.sqlite3"
            with closing(sqlite3.connect(archive)) as db, db:
                db.executescript("CREATE TABLE signals(signal_id TEXT PRIMARY KEY, payload TEXT, archived_at_utc TEXT);"
                                 "CREATE TABLE outcomes(signal_id TEXT PRIMARY KEY, payload TEXT);")
                for ticker, day, target, published in [
                    ("JAN", "2026-12-31", "2027-01-04", "2026-12-31T22:30:00Z"),
                    ("FEB", "2027-01-29", "2027-02-01", "2027-01-29T22:30:00Z"),
                ]:
                    signal = {"date": day, "signal_date": day, "target_date": target, "ticker": ticker,
                              "predicted_class": 1, "high_amplitude_score": .8, "amplitude_threshold_q": 2.,
                              "signal_kind": "prospective", "model_name": "test", "model_version": "2027",
                              "model_sha256": "a" * 64, "generated_at_utc": published}
                    db.execute("INSERT INTO signals VALUES (?, ?, ?)", (ticker, json.dumps(signal), published))
                db.execute("INSERT INTO outcomes VALUES (?, ?)",
                           ("JAN", json.dumps({"observed_class": 1, "observed_amplitude": 2.5})))
            before = archive.read_bytes()
            with self.app_context(archive) as app:
                self.assert_clean(app)
                self.assertEqual(app.multiselect(key="comparison_sources").value, ["Historique 2026", "Suivi quotidien"])
                self.assertEqual(set(app.dataframe[0].value.target_date.dt.year), {2026, 2027})

                app.radio(key="comparison_date_mode").set_value("Par année").run()
                self.assertEqual(app.selectbox(key="comparison_target_year").options, ["2027", "2026"])
                app.selectbox(key="comparison_target_year").set_value(2026).run()
                self.assertEqual(set(app.dataframe[0].value.target_date.dt.year), {2026})
                app.selectbox(key="comparison_target_year").set_value(2027).run()
                table = app.dataframe[0].value.set_index("ticker")
                self.assertEqual(set(table.index), {"JAN", "FEB"})
                self.assertEqual(table.loc["JAN", "comparison_status"], "Correcte")
                self.assertEqual(table.loc["FEB", "comparison_status"], "En attente")
                self.assertTrue(table.archive_source.eq("Suivi quotidien").all())

                app.radio(key="comparison_date_mode").set_value("Par mois").run()
                app.selectbox(key="comparison_month").set_value(pd.Period("2027-01")).run()
                self.assertEqual(app.dataframe[0].value.ticker.tolist(), ["JAN"])

                app.radio(key="comparison_date_mode").set_value("Une séance").run()
                captures = []
                download = st.download_button

                def capture(label, data, *args, **kwargs):
                    captures.append(pd.read_csv(io.BytesIO(data)))
                    return download(label, data, *args, **kwargs)

                with patch.object(st, "download_button", side_effect=capture):
                    app.selectbox(key="comparison_date").set_value(pd.Timestamp("2026-12-04")).run()
                self.assert_clean(app)
                table = app.dataframe[0].value
                self.assertEqual(len(table), 100)
                self.assertTrue(table.archive_source.eq("Historique 2026").all())
                row = table.set_index("ticker").loc["MSFT"]
                self.assertEqual(row.comparison_status, "Incorrecte")
                self.assertAlmostEqual(row.observed_amplitude, 2.90, places=2)
                self.assertEqual(len(captures[-1]), 100)
                self.assertEqual(captures[-1].set_index("ticker").loc["MSFT", "archive_source"], "Historique 2026")
                self.assertEqual(before, archive.read_bytes())

                # A new target changes the selectbox identity during the archive refresh.
                with closing(sqlite3.connect(archive)) as db, db:
                    signal = json.loads(db.execute("SELECT payload FROM signals WHERE signal_id = ?", ("FEB",))
                                        .fetchone()[0])
                    published = "2027-02-26T22:30:00Z"
                    signal.update(date="2027-02-26", signal_date="2027-02-26", target_date="2027-03-01",
                                  ticker="MAR", generated_at_utc=published)
                    db.execute("INSERT INTO signals VALUES (?, ?, ?)", ("MAR", json.dumps(signal), published))

                before = archive.read_bytes()
                # AppTest does not drive the browser's timed fragment. Exercise the full rerun.
                del app.session_state["daily_archive_signature"]
                app.run()
                self.assert_clean(app)
                self.assertIn("01/03/2027", app.selectbox(key="comparison_date").options)
                self.assertEqual(app.selectbox(key="comparison_date").value, pd.Timestamp("2026-12-04"))
                pd.testing.assert_frame_equal(table, app.dataframe[0].value)
                self.assertEqual(before, archive.read_bytes())

    def test_real_archives_correct_incorrect_pending_and_separate_statistics(self):
        with self.app_context() as app:
            self.assert_clean(app)
            table = app.dataframe[0].value
            self.assertEqual(len(table), 200)
            self.assertEqual(set(table.comparison_status), {"Correcte", "Incorrecte", "En attente"})
            historical = table[table.signal_status.eq("Rejeu historique")].set_index("ticker")
            self.assertEqual(historical.loc["AAPL", "comparison_status"], "Incorrecte")
            self.assertEqual(historical.loc["MSFT", "comparison_status"], "Correcte")
            self.assertEqual(self.metric(app, "Correctes"), "55")
            self.assertEqual(self.metric(app, "Incorrectes"), "45")
            self.assertEqual(self.metric(app, "En attente"), "100")
            self.assertEqual(self.metric(app, "Séances cibles couvertes"), "2")
            rates = [m.value for m in app.metric if m.label.startswith("Taux de prévisions correctes")]
            self.assertEqual(sorted(rates), sorted(["55.0%", "—"]))
            self.assertTrue(any("55 correctes sur 100 évaluées" in item.value for item in app.caption))
            matrices = [item.value.to_numpy().tolist() for item in app.dataframe[1:3]]
            self.assertIn([[1, 45], [0, 54]], matrices)
            self.assertIn([[0, 0], [0, 0]], matrices)

    def test_filters_pending_only_no_match_and_no_source(self):
        with self.app_context() as app:
            app.multiselect(key="comparison_kinds").set_value(["prospective"]).run()
            self.assert_clean(app)
            self.assertEqual(len(app.dataframe[0].value), 100)
            self.assertTrue(app.dataframe[0].value.comparison_status.eq("En attente").all())
            self.assertTrue(any("Aucun résultat observé" in x.value for x in app.info))
            self.assertEqual(next(m.value for m in app.metric if m.label.startswith("Taux de prévisions correctes")), "—")
            app.multiselect(key="comparison_tickers").set_value(["AAPL"]).run()
            self.assertEqual(len(app.dataframe[0].value), 1)
            app.multiselect(key="comparison_dates").set_value([pd.Timestamp("2026-11-23")]).run()
            self.assert_clean(app)
            self.assertTrue(app.dataframe[0].value.empty)
            self.assertEqual(self.metric(app, "Évaluées"), "0")
            app.multiselect(key="comparison_kinds").set_value(["historical_replay"]).run()
            self.assertEqual(len(app.dataframe[0].value), 1)
            self.assertEqual(app.dataframe[0].value.comparison_status.iloc[0], "Incorrecte")
            app.multiselect(key="comparison_sources").set_value([]).run()
            self.assert_clean(app)
            self.assertTrue(any("Sélectionnez au moins une archive" in x.value for x in app.info))

    def test_unarchived_session_and_range_exclude_non_sessions(self):
        with self.app_context() as app:
            app.radio(key="comparison_date_mode").set_value("Une séance").run()
            app.checkbox(key="comparison_search").check().run()
            app.date_input(key="comparison_search_date").set_value(pd.Timestamp("2026-11-19").date()).run()
            self.assert_clean(app)
            self.assertTrue(app.dataframe[0].value.empty)
            self.assertTrue(any("19/11/2026 — Aucun signal archivé" in x.value for x in app.info))
            app.radio(key="comparison_date_mode").set_value("Plage de dates").run()
            app.date_input(key="comparison_range").set_value((pd.Timestamp("2026-11-21").date(),
                                                              pd.Timestamp("2026-11-23").date())).run()
            self.assert_clean(app)
            self.assertEqual(len(app.dataframe[0].value), 100)
            self.assertTrue(app.dataframe[0].value.target_date.eq(pd.Timestamp("2026-11-23")).all())
            app.date_input(key="comparison_range").set_value((pd.Timestamp("2026-11-21").date(),
                                                              pd.Timestamp("2026-11-22").date())).run()
            self.assert_clean(app)
            self.assertTrue(app.dataframe[0].value.empty)
            self.assertTrue(any("aucune séance NYSE" in x.value for x in app.info))

    def test_prepared_batch_archive_multi_selection_and_range(self):
        from risk_ai.batch_replay import DEFAULT_ARCHIVE
        if not DEFAULT_ARCHIVE.exists():
            self.skipTest("Batch demo archive not prepared")
        with self.app_context() as app:
            app.multiselect(key="comparison_sources").set_value(["Rejeux historiques par lot"]).run()
            self.assert_clean(app)
            selected = list(pd.to_datetime(["2026-11-12", "2026-11-19", "2026-11-23"]))
            app.multiselect(key="comparison_dates").set_value(selected).run()
            self.assertEqual(app.dataframe[0].value.target_date.nunique(), 3)
            self.assertEqual(len(app.dataframe[0].value), 300)
            app.radio(key="comparison_date_mode").set_value("Plage de dates").run()
            app.date_input(key="comparison_range").set_value((selected[1].date(), selected[2].date())).run()
            self.assert_clean(app)
            self.assertEqual(set(app.dataframe[0].value.target_date), set(selected[1:]))
            self.assertTrue(any("20/11/2026 — Aucun signal archivé" in x.value for x in app.info))

    def test_2026_single_multiple_range_and_missing_date_are_read_only(self):
        from risk_ai.batch_replay import year_archive
        if not year_archive(2026).exists():
            self.skipTest("Full 2026 archive not prepared")
        with self.app_context() as app:
            app.button(key="comparison_year").click().run()
            self.assert_clean(app)
            options = app.selectbox(key="comparison_date").options
            self.assertIn("02/01/2026", options)
            self.assertNotIn("01/01/2026", options)
            self.assertGreater(len(options), 200)
            app.selectbox(key="comparison_date").set_value(pd.Timestamp("2026-01-02")).run()
            self.assert_clean(app)
            table = app.dataframe[0].value
            self.assertEqual(len(table), 100)
            self.assertTrue(table.signal_date.eq(pd.Timestamp("2025-12-31")).all())
            app.radio(key="comparison_date_mode").set_value("Plusieurs séances").run()
            app.multiselect(key="comparison_dates").set_value(list(pd.to_datetime(["2026-01-02", "2026-11-19"]))).run()
            self.assertEqual(len(app.dataframe[0].value), 200)
            self.assertEqual(self.metric(app, "Séances cibles couvertes"), "2")
            app.radio(key="comparison_date_mode").set_value("Plage de dates").run()
            app.date_input(key="comparison_range").set_value((pd.Timestamp("2026-01-01").date(),
                                                              pd.Timestamp("2026-01-09").date())).run()
            self.assert_clean(app)
            self.assertEqual(app.dataframe[0].value.target_date.nunique(), 6)
            app.radio(key="comparison_date_mode").set_value("Une séance").run()
            app.selectbox(key="comparison_date").set_value(pd.Timestamp("2026-12-07")).run()
            self.assertTrue(app.dataframe[0].value.comparison_status.eq("En attente").all())
            app.checkbox(key="comparison_search").check().run()
            app.date_input(key="comparison_search_date").set_value(pd.Timestamp("2026-12-08").date()).run()
            self.assert_clean(app)
            self.assertTrue(app.dataframe[0].value.empty)
            self.assertTrue(any("Aucun signal archivé" in x.value for x in app.info))
            app.date_input(key="comparison_search_date").set_value(pd.Timestamp("2026-01-01").date()).run()
            self.assert_clean(app)
            self.assertTrue(any("Marché fermé" in x.value for x in app.info))
