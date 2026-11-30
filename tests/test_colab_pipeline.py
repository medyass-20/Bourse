"""Tests synthetiques du nouveau parcours Colab (aucun entrainement)."""
from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import exchange_calendars as xc

from src import colab_pipeline as qp
from src.colab_pipeline import (
    FEATURES,
    TradingCosts,
    _daily_feature_batch,
    _rank_predictions,
    _validation_rows,
    build_open_close_panel,
    daily_metrics,
)


def _synthetic_panel():
    cal = xc.get_calendar("XNYS", start="2024-01-02", end="2024-07-01")
    dates = pd.DatetimeIndex(cal.sessions).tz_localize(None)[:76]
    tickers = [f"T{i:02d}" for i in range(12)]
    prices = []
    for ticker_no, ticker in enumerate(tickers):
        for day_no, date in enumerate(dates):
            if ticker == "T00" and day_no == 65:
                continue
            open_price = 100 + ticker_no + day_no / 10
            realized = (ticker_no - 5) / 1_000
            close = open_price * (1 + realized)
            prices.append({"date": date, "ticker": ticker, "open": open_price,
                           "high": max(open_price, close) * 1.01,
                           "low": min(open_price, close) * 0.99,
                           "close": close, "volume": 1_000_000})
    prices = pd.DataFrame(prices)
    market = pd.DataFrame({"date": dates, "sp500": np.arange(len(dates)) + 5000,
                           "vix": 20.0})
    keys = prices.loc[prices.date.isin(dates[60:75]), ["date", "ticker"]].copy()
    for number, feature in enumerate(FEATURES):
        keys[feature] = ((keys.ticker.str[1:].astype(int) + number) % 12 + 1) / 12
    return keys, prices, market


def test_target_open_close_and_all_relevance_zero_rows_kept():
    panel, prices, market = _synthetic_panel()
    data, report = build_open_close_panel(panel, prices, market)
    sample = data[(data.date == data.date.min()) & (data.ticker == "T11")].iloc[0]
    target_price = prices[(prices.date == sample.target_date) & (prices.ticker == "T11")].iloc[0]
    assert np.isclose(sample.target_return, target_price.close / target_price.open - 1)
    complete_day = data[data.true_top_available].date.min()
    relevance = data[(data.date == complete_day) & data.eligible_at_j].relevance
    assert relevance.value_counts().to_dict() == {2.0: 5, 1.0: 5, 0.0: 2}
    assert report["old_label_columns_ignored"] == []


def test_hole_does_not_become_a_false_next_session_or_valid_window():
    panel, prices, market = _synthetic_panel()
    data, report = build_open_close_panel(panel, prices, market)
    hole_date = market.date.iloc[65]
    previous = market.date.iloc[64]
    following = market.date.iloc[66]
    before = data[(data.date == previous) & (data.ticker == "T00")].iloc[0]
    after = data[(data.date == following) & (data.ticker == "T00")].iloc[0]
    assert before.target_date == hole_date
    assert not before.target_known
    assert not before.true_top_available
    assert not after.eligible_at_j
    assert report["quote_holes"]


def test_daily_metrics_top5_top10_and_costs():
    panel, prices, market = _synthetic_panel()
    data, _ = build_open_close_panel(panel, prices, market)
    valid = data[data.true_top_available]
    date = valid.date.min()
    one_day = valid[valid.date == date].copy()
    # Score parfait: meilleur rendement realise en premier.
    pred = _rank_predictions(one_day, -one_day.realized_rank.to_numpy())
    costs = TradingCosts(buy_fee_bps=10, sell_fee_bps=10, hypothetical=True)
    metric = daily_metrics(pred, costs).iloc[0]
    assert metric.hits5 == 5
    assert metric.hits10 == 10
    assert metric.net_return5 < metric.gross_return5
    assert metric.universe_net_return5 < metric.universe_return5
    assert metric.evaluated


def test_missing_open_preserves_signal_universe_and_coverage():
    panel, prices, market = _synthetic_panel()
    signal_date, target_date = market.date.iloc[60:62]
    prices.loc[prices.date.eq(target_date) & prices.ticker.eq("T11"), "open"] = np.nan
    data, _ = build_open_close_panel(panel, prices, market)
    day = data.loc[data.date.eq(signal_date) & data.eligible_at_j]
    assert len(day) == 12
    assert (~day.target_known).sum() == 1
    assert not day.true_top_available.any()
    rows = _validation_rows(data, signal_date, target_date)
    scores = rows["range_1_rk"].to_numpy()
    metrics = daily_metrics(_rank_predictions(rows, scores), TradingCosts())
    assert len(metrics) == 1 and not metrics.evaluated.any()


def test_historical_and_daily_features_match_after_a_gap():
    panel, prices, market = _synthetic_panel()
    historical, _ = build_open_close_panel(panel, prices, market)
    date = market.date.iloc[70]
    daily = _daily_feature_batch(prices, market, date).set_index("ticker").sort_index()
    eligible = historical.loc[historical.date.eq(date) & historical.eligible_at_j]
    expected = eligible.set_index("ticker").sort_index()
    assert "T00" not in daily.index
    pd.testing.assert_frame_equal(
        daily[FEATURES], expected[FEATURES], check_dtype=False,
        check_index_type=False, rtol=1e-9,
    )


def test_top5_remains_evaluable_with_fewer_than_ten_titles():
    panel, prices, market = _synthetic_panel()
    panel = panel.loc[panel.ticker.lt("T08")]
    data, _ = build_open_close_panel(panel, prices, market)
    rows = data.loc[data.date.eq(data.date.min()) & data.eligible_at_j]
    assert len(rows) == 8 and rows.true_top5_available.all()
    metric = daily_metrics(_rank_predictions(rows, -rows.realized_rank.to_numpy()), TradingCosts()).iloc[0]
    assert metric.evaluated and not metric.evaluated10
    assert metric.hits5 == 5 and np.isnan(metric.hits10)


def test_validation_resume_and_verdict_without_fitting(tmp_path: Path):
    panel, prices, market = _synthetic_panel()
    data, _ = build_open_close_panel(panel, prices, market)
    dates = market.date
    folds = [{"fold": 1, "valid_start": dates.iloc[62], "valid_stop": dates.iloc[74]}]
    costs = TradingCosts()
    with patch.object(qp, "chronological_folds", return_value=(folds, None)), \
         patch.object(qp, "_training_rows", return_value=data.iloc[:12]), \
         patch.object(qp, "_inner_choice", return_value=({}, {})), \
         patch.object(qp, "_fit_model", return_value={}) as fit, \
         patch.object(qp, "_predict_model", side_effect=lambda model, rows: rows.range_1_rk.to_numpy()):
        first = qp.run_validation(data, tmp_path, {"fixture": "synthetic"}, costs)
        second = qp.run_validation(data, tmp_path, {"fixture": "synthetic"}, costs)
    assert len(first["completed_now"]) == len(second["reused"]) == 6
    assert fit.call_count == 2
    summary, _, intervals, decision = qp.validation_verdict(tmp_path)
    assert len(summary) == 6
    assert set(intervals.metric) == {"hits5", "hits10", "net_return5", "net_return10",
                                     "gross_return5", "gross_return10"}
    assert decision["method"] in {"logistique", "ranker"}
    marker_path = tmp_path / "folds" / "fold_1" / "ranker" / "DONE.json"
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    marker["files"] = {}
    marker_path.write_text(json.dumps(marker), encoding="utf-8")
    try:
        qp.validation_verdict(tmp_path)
    except ValueError as error:
        assert "corrompu" in str(error)
    else:
        raise AssertionError("Le verdict a accepté un manifeste incomplet.")


def test_daily_archive_publication_respects_open(tmp_path: Path):
    day = pd.Timestamp("2024-01-08")
    before = pd.Timestamp("2024-01-09 14:29:00Z")
    at_open = pd.Timestamp("2024-01-09 14:30:00Z")
    batch = pd.DataFrame({"date": day, "ticker": [f"T{i}" for i in range(10)]})
    batch = batch.assign(**dict.fromkeys(FEATURES, 1.0))
    (tmp_path / "model.joblib").write_bytes(b"synthetic")
    archive = tmp_path / "archive"
    metadata = {"cutoff_date": "2024-01-08"}
    with patch.object(qp, "_load_candidate_metadata", return_value=metadata), \
         patch.object(qp.joblib, "load", return_value={}), \
         patch.object(qp, "_predict_model", return_value=np.arange(10)), \
         patch.object(qp, "_utc_now", side_effect=[before, before, before, at_open]):
        try:
            qp.classify_next_session(tmp_path, batch, archive)
        except ValueError as error:
            assert "hors delai" in str(error)
        else:
            raise AssertionError("Une publication après l'ouverture a été acceptée.")
        assert not (archive / "2024-01-08").exists()
    with patch.object(qp, "_load_candidate_metadata", return_value=metadata), \
         patch.object(qp.joblib, "load", return_value={}), \
         patch.object(qp, "_predict_model", return_value=np.arange(10)), \
         patch.object(qp, "_utc_now", return_value=before):
        published, _ = qp.classify_next_session(tmp_path, batch, archive, top_k=5)
    archived = qp.load_daily_archive(archive, day, top_k=5)
    assert archived.ticker.tolist() == published.ticker.tolist() == ["T9", "T8", "T7", "T6", "T5"]

