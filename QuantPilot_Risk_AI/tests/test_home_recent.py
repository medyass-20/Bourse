"""Recent home, exact market-session changes, archived forecasts and explicit replay."""
from contextlib import ExitStack, contextmanager
import hashlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from risk_ai.config import PROJECT_DIR, REPORTS_DIR
from risk_ai.home import completed_session, home_context, market_snapshot
from risk_ai.runtime import load_runtime


def example_prices():
    return pd.DataFrame({"date": pd.to_datetime(["2026-12-03", "2026-12-04", "2026-12-07"] * 3),
        "ticker": ["AAPL"] * 3 + ["BBB"] * 3 + ["CCC"] * 3,
        "close": [95., 100., 102., 200., np.nan, 220., 90., 100., np.nan]})


class MarketSnapshotTests(unittest.TestCase):
    def test_monday_uses_friday_and_signed_percentage(self):
        snapshot, _ = market_snapshot(example_prices(), "2026-12-07")
        row = snapshot.set_index("ticker").loc["AAPL"]
        self.assertAlmostEqual(row.change_pct, 2.)
        self.assertEqual(row.previous_close, 100.)
        self.assertEqual(snapshot.attrs["previous_date"], pd.Timestamp("2026-12-04"))
        friday, _ = market_snapshot(example_prices(), "2026-12-04")
        self.assertAlmostEqual(friday.set_index("ticker").loc["AAPL", "change_pct"], 100 * (100 / 95 - 1))

    def test_missing_close_does_not_fall_back_to_thursday(self):
        snapshot, _ = market_snapshot(example_prices(), "2026-12-07")
        by_ticker = snapshot.set_index("ticker")
        self.assertTrue(pd.isna(by_ticker.loc["BBB", "change_pct"]))
        self.assertTrue(pd.isna(by_ticker.loc["CCC", "close"]))
        self.assertTrue(pd.isna(by_ticker.loc["CCC", "change_pct"]))
        missing_friday = example_prices().loc[lambda p: p.date.ne(pd.Timestamp("2026-12-04"))]
        missing, _ = market_snapshot(missing_friday, "2026-12-07")
        self.assertTrue(missing.change_pct.isna().all())

    def test_previous_session_handles_holiday_and_early_close(self):
        prices = pd.DataFrame({"date": pd.to_datetime(["2026-11-25", "2026-11-27"]),
                               "ticker": ["AAPL", "AAPL"], "close": [100., 98.]})
        snapshot, _ = market_snapshot(prices, "2026-11-27")
        self.assertEqual(snapshot.attrs["previous_date"], pd.Timestamp("2026-11-25"))
        self.assertAlmostEqual(snapshot.change_pct.iloc[0], -2.)
        self.assertEqual(completed_session("2026-11-27T18:01:00Z"), pd.Timestamp("2026-11-27"))

    def test_in_progress_monday_is_excluded_from_recent_prices(self):
        self.assertEqual(completed_session("2026-12-07T20:59:00Z"), pd.Timestamp("2026-12-04"))
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            path = folder / "prices.parquet"
            example_prices().to_parquet(path, index=False)
            spec = {"prices": path, "dataset": folder / "absent.parquet", "models": folder,
                    "reports": folder, "archive": None, "notice": ""}
            with patch("risk_ai.home.REPORTS_DIR", folder), patch("risk_ai.home.PRICES_PATH", path), \
                    patch("risk_ai.home._historical_spec", side_effect=AssertionError("No historical replay loading")):
                context = home_context(spec, now=pd.Timestamp("2026-12-07T20:59:00Z"))
            self.assertEqual(context["quote_date"], pd.Timestamp("2026-12-04"))
            self.assertEqual(context["snapshot"].set_index("ticker").loc["AAPL", "close"], 100.)


@unittest.skipUnless((REPORTS_DIR / "step6_final/prospective/signals.sqlite3").is_file(), "Recent demo artifacts required")
class RecentHomeTests(unittest.TestCase):
    @contextmanager
    def app_context(self, context=None):
        import streamlit as st
        from streamlit.testing.v1 import AppTest
        paths = list(PROJECT_DIR.rglob("*.sqlite3"))
        before = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
        exports, htmls = [], []
        original_download, original_html = st.download_button, st.html

        def capture(*args, **kwargs):
            value = kwargs.get("data", args[1] if len(args) > 1 else None)
            exports.append(pd.read_csv(io.BytesIO(value)))
            return original_download(*args, **kwargs)

        def html(value, **kwargs):
            if isinstance(value, str) and 'class="qp-ticker"' in value:
                htmls.append(value)
            return original_html(value, **kwargs)

        with ExitStack() as stack:
            stack.enter_context(patch("risk_ai.home.completed_session", return_value=pd.Timestamp("2026-12-07")))
            stack.enter_context(patch("streamlit.download_button", side_effect=capture))
            stack.enter_context(patch("streamlit.html", side_effect=html))
            if context is not None:
                stack.enter_context(patch("risk_ai.home.home_context", return_value=context))
            for target in ["risk_ai.signals.issue_signals", "risk_ai.signals.associate_results",
                           "risk_ai.inference.load_bundle", "src.ingestion.fetch_prices", "risk_ai.modeling.fit_final_models"]:
                stack.enter_context(patch(target, side_effect=AssertionError("Home reads published data only")))
            app = AppTest.from_file(str(PROJECT_DIR / "app.py"), default_timeout=40).run()
            yield app, exports, htmls
        self.assertEqual(before, {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})

    def metric(self, app, label):
        return next(m.value for m in app.metric if m.label == label)

    def assert_clean(self, app):
        self.assertFalse(app.exception)
        self.assertFalse(app.error)

    def test_recent_dates_counter_and_quiet_header(self):
        with self.app_context() as (app, exports, htmls):
            self.assert_clean(app)
            self.assertEqual(self.metric(app, "Date des cours"), "04/12/2026")
            self.assertEqual(self.metric(app, "Données utilisées (J)"), "04/12/2026")
            self.assertEqual(self.metric(app, "Séance cible (J+1)"), "07/12/2026")
            self.assertTrue(any("Cours de clôture en attente" in x.value for x in app.caption))
            self.assertFalse(any("Prévision pas encore publiée" in x.value for x in app.caption))
            self.assertTrue(any("Clôtures ajustées" in x.value and "03/12/2026" in x.value for x in app.caption))
            self.assertFalse(any("SHA-256" in x.value or "DEMONSTRATION" in x.value for x in app.caption))
            self.assertFalse(any("DEMONSTRATION" in x.value for x in app.info))
            self.assertIn("Performance historique", [x.label for x in app.expander])
            self.assertIn("Traçabilité", [x.label for x in app.expander])
            table = app.dataframe[0].value
            changes = table.change_pct.dropna()
            self.assertEqual(self.metric(app, "Actions en hausse"), f"{int(changes.gt(0).sum())} / {len(changes)}")
            self.assertEqual(set(exports[-1].signal_kind), {"prospective"})
            self.assertTrue(htmls and all("qp-quote" in html for html in htmls))

    def test_recent_to_historical_and_filters_keep_archive_exports(self):
        with self.app_context() as (app, exports, _):
            app.radio(key="home_mode").set_value("Rejeu historique").run()
            self.assert_clean(app)
            self.assertEqual(self.metric(app, "Date des cours"), "20/11/2026")
            self.assertEqual(self.metric(app, "Séance cible (J+1)"), "23/11/2026")
            self.assertTrue(any("Rejeu historique" in x.value for x in app.caption))
            self.assertEqual(set(exports[-1].signal_kind), {"historical_replay"})
            app.multiselect(key="current_tickers").set_value(["MSFT"]).run()
            self.assertEqual(exports[-1].ticker.tolist(), ["MSFT"])
            app.radio(key="home_mode").set_value("Données récentes").run()
            self.assert_clean(app)
            self.assertEqual(self.metric(app, "Date des cours"), "04/12/2026")
            self.assertEqual(set(exports[-1].signal_kind), {"prospective"})

    def test_missing_quote_and_different_signal_date_are_explicit(self):
        context = home_context(load_runtime(), now=pd.Timestamp("2026-12-07T22:00:00Z"))
        prices = pd.DataFrame({"date": pd.to_datetime(["2026-12-04", "2026-12-07"] * 2),
                               "ticker": ["AAPL", "AAPL", "MSFT", "MSFT"], "close": [100., 102., 200., np.nan]})
        context["snapshot"], context["closes"] = market_snapshot(prices, "2026-12-07")
        context["quote_date"] = pd.Timestamp("2026-12-07")
        with self.app_context(context) as (app, _, htmls):
            self.assert_clean(app)
            self.assertEqual(self.metric(app, "Date des cours"), "07/12/2026")
            self.assertEqual(self.metric(app, "Données utilisées (J)"), "04/12/2026")
            self.assertEqual(self.metric(app, "Actions en hausse"), "1 / 1")
            self.assertIn("Indisponible", htmls[-1])
            self.assertNotIn("$nan", htmls[-1])
            self.assertIn("recent_close", app.dataframe[0].value)

    def test_no_forecast_keeps_recent_prices_visible(self):
        context = home_context(load_runtime(), now=pd.Timestamp("2026-12-07T22:00:00Z"))
        context["signals"] = pd.DataFrame()
        context["latest_closed"] = context["quote_date"]
        with self.app_context(context) as (app, exports, _):
            self.assert_clean(app)
            self.assertEqual(self.metric(app, "Date des cours"), "04/12/2026")
            self.assertEqual(self.metric(app, "Séance cible (J+1)"), "—")
            self.assertTrue(any("Prévision pas encore publiée" in x.value for x in app.caption))
            self.assertFalse(exports)
            self.assertEqual(len(app.dataframe[0].value), 100)
