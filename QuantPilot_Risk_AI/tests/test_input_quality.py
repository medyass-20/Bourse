"""Targeted input, calendar, causality and exclusion-ledger acceptance tests."""
import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal, assert_series_equal

from risk_ai.__main__ import build_dataset, prepare_dataset
from risk_ai.config import FEATURES
from risk_ai.data_loader import load_sources
from risk_ai.features import build_features, validate_ohlcv
from risk_ai.inference import predict_frame
from risk_ai.input_validation import normalize_sources


def panel(n=150):
    # Nonconstant returns keep volatility ratios meaningful in formula comparisons.
    dates = pd.bdate_range("2024-01-01", periods=n)
    i = np.arange(n)
    close = 100 * np.exp(np.cumsum(0.002 + 0.01 * np.sin(i)))
    frames = [pd.DataFrame({"date": dates, "ticker": ticker, "open": close * scale * 1.002,
        "high": close * scale * 1.03, "low": close * scale * .97,
        "close": close * scale, "volume": 1000. + i * 2})
        for ticker, scale in [("AAA", 1.), ("BBB", 1.2)]]
    market = pd.DataFrame({"date": dates, "sp500": 4000 * np.exp(np.cumsum(.001 + .003 * np.cos(i))),
                           "vix": 18. + np.sin(i / 5)})
    return pd.concat(frames, ignore_index=True), market


class FixedScorer:
    """Feature-dependent frozen predictor, without fitting or reading model artifacts."""
    def predict_proba(self, frame):
        score = 1 / (1 + np.exp(-(frame.RV20 + frame.Return1)))
        return np.column_stack([1 - score, score])


class InputQualityTests(unittest.TestCase):
    def test_invalid_ohlc_and_volumes_are_rejected(self):
        prices, _ = panel(3)
        for col in ["open", "high", "low", "close", "volume"]:
            values = [None, pd.NA, np.nan, np.inf, -np.inf, -1., "invalid", True, 1j]
            if col != "volume":
                values += [0.]
            for value in values:
                with self.subTest(column=col, value=value):
                    bad = prices.astype({col: object})
                    bad.loc[0, col] = value
                    with self.assertRaises(ValueError):
                        validate_ohlcv(bad)
        # Coherent but negative OHLC must also fail (not just inconsistent bounds).
        bad = prices.copy()
        bad.loc[0, ["open", "high", "low", "close"]] = -1.
        with self.assertRaises(ValueError):
            validate_ohlcv(bad)

    def test_zero_volume_and_roundoff_are_valid(self):
        prices, _ = panel(3)
        prices.loc[0, "volume"] = 0
        prices.loc[0, "high"] = prices.loc[0, "open"] - 1e-14
        validate_ohlcv(prices)

    def test_inconsistent_ohlc_is_rejected(self):
        prices, _ = panel(3)
        for col, value in [("low", 10000.), ("high", .01)]:
            with self.subTest(column=col):
                bad = prices.copy()
                bad.loc[0, col] = value
                with self.assertRaises(ValueError):
                    validate_ohlcv(bad)

    def test_invalid_dates_and_tickers_are_rejected(self):
        prices, market = panel(3)
        for value in [None, pd.NaT, "NaT", "2024-02-30", "invalid", 1, True,
                      "2024-01-01T12:00:00", "2024-01-01T00:00:00Z"]:
            for label in ["prices", "market"]:
                with self.subTest(table=label, date=value):
                    p, m = prices.copy(), market.copy()
                    bad = p if label == "prices" else m
                    bad["date"] = bad.date.astype(object)
                    bad.loc[0, "date"] = value
                    with self.assertRaises(ValueError):
                        normalize_sources(p, m)
        for value in [None, np.nan, "", "  ", 123, True, "AA A", "A\nA", "A/"]:
            with self.subTest(ticker=value):
                bad = prices.copy()
                bad.loc[0, "ticker"] = value
                with self.assertRaises(ValueError):
                    normalize_sources(bad, market)

    def test_normalization_does_not_mutate_inputs(self):
        prices, market = panel(3)
        prices["date"] = prices.date.dt.strftime("%Y-%m-%d")
        prices.loc[prices.ticker.eq("AAA"), "ticker"] = " brk.b "
        before_p, before_m = prices.copy(deep=True), market.copy(deep=True)
        p, _ = normalize_sources(prices, market)
        self.assertIn("BRK.B", p.ticker.tolist())
        assert_frame_equal(prices, before_p)
        assert_frame_equal(market, before_m)

    def test_bad_schema_duplicates_and_calendar_mismatch_are_rejected(self):
        prices, market = panel(3)
        cases = [(prices.drop(columns="open"), market), (prices, market.drop(columns="vix")),
                 (prices.iloc[:0], market), (prices, market.iloc[:0]),
                 (pd.concat([prices, prices.iloc[[0]]]), market),
                 (prices, pd.concat([market, market.iloc[[0]]])),
                 (prices, market.iloc[1:]),
                 (pd.concat([prices, prices[["open"]]], axis=1), market)]
        for p, m in cases:
            with self.subTest(columns=p.columns.tolist(), market_rows=len(m)):
                with self.assertRaises(ValueError):
                    normalize_sources(p, m)
        duplicate = prices.copy()
        duplicate.loc[1, "date"] = duplicate.loc[0, "date"]
        duplicate.loc[1, "ticker"] = " aaa "
        with self.assertRaises(ValueError):
            normalize_sources(duplicate, market)

    def test_invalid_market_values_are_rejected(self):
        prices, market = panel(3)
        for col in ["sp500", "vix"]:
            for value in [None, np.nan, np.inf, -np.inf, 0, -1, "invalid", True]:
                with self.subTest(column=col, value=value):
                    bad = market.astype({col: object})
                    bad.loc[0, col] = value
                    with self.assertRaises(ValueError):
                        normalize_sources(prices, bad)

    def test_loader_and_dataset_write_only_requested_outputs(self):
        prices, market = panel(90)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pp, mp = root / "prices.parquet", root / "market.parquet"
            prices.to_parquet(pp, index=False)
            market.to_parquet(mp, index=False)
            before = [hashlib.sha256(p.read_bytes()).hexdigest() for p in (pp, mp)]
            loaded_p, loaded_m = load_sources(pp, mp)
            assert_frame_equal(loaded_p, prices.astype({"ticker": "string"}))
            assert_frame_equal(loaded_m, market)
            info = build_dataset(pp, mp, root / "dataset.parquet", root / "info.json",
                                 audit_path=root / "audit.json", exclusions_path=root / "exclusions.csv")
            self.assertEqual(info["exclusion_counts"], {"insufficient_history": 120})
            self.assertEqual(info["unavailable_target_counts"], {"next_session_unavailable": 2})
            journal = pd.read_csv(root / "exclusions.csv")
            self.assertTrue(journal[["date", "ticker", "reason"]].notna().all(axis=None))
            self.assertEqual(before, [hashlib.sha256(p.read_bytes()).hexdigest() for p in (pp, mp)])
            prices.loc[0, "close"] = 0
            prices.to_parquet(pp, index=False)
            with self.assertRaises(ValueError):
                load_sources(pp, mp)


class HistoricalWindowTests(unittest.TestCase):
    def test_gap_invalidates_dependent_windows_then_recovers(self):
        prices, market = panel()
        dates = market.date
        complete = build_features(prices, market).set_index(["ticker", "date"])
        hole = dates.iloc[70]
        broken = prices.loc[~(prices.ticker.eq("AAA") & prices.date.eq(hole))]
        features = build_features(broken, market).set_index(["ticker", "date"])
        self.assertNotIn(("AAA", hole), features.index)
        self.assertTrue(np.isnan(features.loc[("AAA", dates.iloc[71]), "Return1"]))
        self.assertTrue(np.isnan(features.loc[("AAA", dates.iloc[75]), "Return5"]))
        self.assertTrue(np.isnan(features.loc[("AAA", dates.iloc[90]), "RV20"]))
        self.assertTrue(np.isnan(features.loc[("AAA", dates.iloc[130]), "RV60"]))
        self.assertTrue(features.loc[("AAA", dates.iloc[131]), FEATURES].notna().all())
        assert_frame_equal(features.loc["BBB"], complete.loc["BBB"])
        assert_series_equal(features.loc[("AAA", dates.iloc[131])],
                            complete.loc[("AAA", dates.iloc[131])], rtol=1e-10, atol=1e-12)
        data, journal = prepare_dataset(broken, market)
        gap_rows = journal[journal.reason.eq("historical_gap")]
        self.assertEqual(len(gap_rows), 60)
        self.assertEqual(set(gap_rows.ticker), {"AAA"})
        self.assertFalse(data[data.ticker.eq("AAA")].date.between(dates.iloc[71], dates.iloc[130]).any())

    def test_all_22_values_match_independent_formulas_on_complete_history(self):
        prices, market = panel(90)
        p = prices[prices.ticker.eq("AAA")].reset_index(drop=True)
        c, v = p.close, p.volume
        r = np.log(c / c.shift())
        rv = {n: r.tail(n).std(ddof=1) * np.sqrt(252) for n in [5, 10, 20, 60]}
        tr = pd.concat([p.high - p.low, (p.high - c.shift()).abs(), (p.low - c.shift()).abs()], axis=1).max(axis=1)
        sp = np.log(market.sp500 / market.sp500.shift())
        expected = {**{f"RV{n}": value for n, value in rv.items()}, "RV5_RV20": rv[5] / rv[20],
            "DailyRange": (p.high.iloc[-1] - p.low.iloc[-1]) / c.iloc[-1],
            "Range5": ((p.high - p.low) / c).tail(5).mean(),
            "ATR14Normalized": tr.tail(14).mean() / c.iloc[-1],
            "BollingerWidth20": 4 * c.tail(20).std(ddof=0) / c.tail(20).mean(),
            "Return1": r.iloc[-1], "Return5": np.log(c.iloc[-1] / c.iloc[-6]),
            "Return20": np.log(c.iloc[-1] / c.iloc[-21]), "MaxAbsReturn5": r.tail(5).abs().max(),
            "DownsideVol20": np.sqrt(r.tail(20).clip(upper=0).pow(2).mean()) * np.sqrt(252),
            "Drawdown20": c.iloc[-1] / c.tail(20).max() - 1,
            "RelativeVolume20": v.iloc[-1] / v.tail(20).mean(),
            "VolumeChange5": np.log(v.iloc[-1] / v.iloc[-6]),
            "Gap": np.log(p.open.iloc[-1] / c.iloc[-2]),
            "SP500Return5": np.log(market.sp500.iloc[-1] / market.sp500.iloc[-6]),
            "SP500Vol20": sp.tail(20).std(ddof=1) * np.sqrt(252), "VIX": market.vix.iloc[-1],
            "VIXChange5": np.log(market.vix.iloc[-1] / market.vix.iloc[-6])}
        features = build_features(prices, market)
        actual = features[features.ticker.eq("AAA")].iloc[-1][FEATURES].astype(float)
        self.assertEqual(set(expected), set(FEATURES))
        assert_series_equal(actual, pd.Series(expected).reindex(FEATURES), check_names=False,
                            rtol=1e-10, atol=1e-12)

    def test_missing_target_does_not_jump_to_later_ticker_session(self):
        prices, market = panel()
        signal, target = market.date.iloc[69], market.date.iloc[70]
        prices = prices.loc[~(prices.ticker.eq("AAA") & prices.date.eq(target))]
        dataset, journal = prepare_dataset(prices, market)
        row = dataset[dataset.ticker.eq("AAA") & dataset.date.eq(signal)].iloc[0]
        self.assertEqual(row.target_date, target)
        self.assertTrue(pd.isna(row.amplitude_next))
        self.assertTrue(row[FEATURES].notna().all())
        event = journal[journal.reason.eq("missing_target_session")]
        self.assertEqual(event[["date", "ticker"]].values.tolist(), [[signal, "AAA"]])

    @patch("risk_ai.inference._utc_now", return_value=pd.Timestamp("2026-01-05T22:00:00Z"))
    def test_inference_before_target_exists_and_future_changes_are_causal(self, clock):
        prices, market = panel()
        signal = market.date.iloc[90]
        baseline = build_features(prices, market)
        altered_p, altered_m = prices.copy(), market.copy()
        altered_p.loc[altered_p.date.gt(signal), ["open", "high", "low", "close"]] *= 3
        altered_p.loc[altered_p.date.gt(signal), "volume"] *= 7
        altered_m.loc[altered_m.date.gt(signal), ["sp500", "vix"]] *= 2
        altered = build_features(altered_p, altered_m)
        assert_frame_equal(baseline[baseline.date.le(signal)], altered[altered.date.le(signal)])
        bundle = {"model_name": "frozen_test", "model": FixedScorer(), "q": 2., "decision_threshold": .5, "version": "test"}
        metadata = {"last_target_date": "2023-12-31", "model_sha256": "0" * 64}
        expected = predict_frame(baseline[baseline.date.eq(signal)], bundle, metadata, signal)
        for available_market in [market, market[market.date.le(signal)]]:
            data, journal = prepare_dataset(prices[prices.date.le(signal)], available_market)
            latest = data[data.date.eq(signal)]
            self.assertEqual(len(latest), 2)
            self.assertTrue(latest.amplitude_next.isna().all())
            actual = predict_frame(latest, bundle, metadata, signal).reset_index(drop=True)
            assert_frame_equal(expected.reset_index(drop=True), actual)
        assert_frame_equal(expected, predict_frame(altered[altered.date.eq(signal)], bundle, metadata, signal))

    def test_zero_volume_is_logged_as_undefined_feature_not_invalid_price(self):
        prices, market = panel(90)
        prices.loc[prices.ticker.eq("AAA"), "volume"] = 0
        with np.errstate(divide="ignore", invalid="ignore"):
            dataset, journal = prepare_dataset(prices, market)
        self.assertEqual(set(dataset.ticker), {"BBB"})
        self.assertEqual(len(journal[journal.reason.eq("undefined_feature")]), 30)
