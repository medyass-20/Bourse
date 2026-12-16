"""Offline regression of the three post-close paths using a copied archive."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from QuantPilot_Risk_AI.risk_ai import daily_cycle as dc
from QuantPilot_Risk_AI.risk_ai.presentation import read_archive
from QuantPilot_Risk_AI.risk_ai.session_calendar import session_pair

ROOT = Path(__file__).resolve().parents[3]
SEED = ROOT / "reports/qpai-prospective-2026-12-14/prospective"


class FixtureBackup:
    name = "fixture"
    basis = dc.BASIS

    def __init__(self, data):
        self.data = data

    def fetch(self, tickers, day):
        return self.data[self.data.ticker.isin(tickers)].copy()


def test_reject_stale_raw_disagreeing_or_ambiguous_backup():
    day = pd.Timestamp("2026-12-15")
    good = pd.DataFrame([dict(date=day, ticker="MS", open=10., high=11., low=9.,
                              close=10., volume=1000)])
    broken = good.assign(open=12.)
    wrong_basis = FixtureBackup(good)
    wrong_basis.basis = "raw"
    for source in [wrong_basis, FixtureBackup(good.assign(date=day - pd.Timedelta(days=1))),
                   FixtureBackup(good.assign(close=10.5)), FixtureBackup(good.assign(volume=0)),
                   FixtureBackup(pd.concat([good, good])), FixtureBackup(broken)]:
        state = {}
        pd.testing.assert_frame_equal(dc.resolve_today(broken, ["MS"], day, state, source), broken)
        assert not state["replacements"]
    state = {}
    repaired = dc.resolve_today(good.iloc[:0], ["MS"], day, state, FixtureBackup(good))
    assert len(repaired) == 1 and state["replacements"] == {"MS": "fixture"}


@pytest.mark.parametrize("case", ["yahoo", "backup", "missed", "late_recovery"])
def test_daily_recovery(tmp_path, monkeypatch, case):
    archive = tmp_path / "daily_signals.sqlite3"
    dc._seed_archive(SEED / "signals.sqlite3", archive)
    original = read_archive(archive).set_index("signal_id")
    prior = pd.read_parquet(SEED / "snapshot_2026-12-11/prices.parquet")
    day = pd.Timestamp("2026-12-14")
    latest = prior[prior.date.eq(prior.date.max())].copy()
    latest["date"] = day
    latest["open"] = latest.close
    latest["high"] = latest.close * 1.03
    latest["low"] = latest.close * .99
    latest["close"] *= 1.01
    good = pd.concat([prior, latest], ignore_index=True)
    broken = good.copy()
    broken.loc[broken.date.eq(day) & broken.ticker.eq("AAPL"), "high"] = 1.
    feed = broken
    backup = FixtureBackup(latest.iloc[:0])
    monkeypatch.setattr(dc, "fetch_prices", lambda *a: (feed.copy(), []))

    def market(*args):
        dates = sorted(feed.date.unique())
        ix = np.arange(len(dates))
        return pd.DataFrame(dict(date=dates, sp500=6000 + ix + np.sin(ix), vix=20 + .01 * ix))

    monkeypatch.setattr(dc, "fetch_market", market)

    def run(stamp, status):
        now = pd.Timestamp(stamp)
        monkeypatch.setattr(dc, "current_session", lambda: (now, day, session_pair(day)))
        monkeypatch.setattr(dc.inference, "_utc_now", lambda: now)
        state = dc.run(tmp_path, confirm_quotes=True, backup=backup)
        assert state["status"] == status, state.get("reason", state)
        return state

    first = run("2026-12-14T21:00Z", "waiting_for_data")
    assert "AAPL" in first["reason"] and first["outcomes_added"] == 0
    if case == "yahoo":
        feed = good
    if case == "backup":
        backup.data = latest
    second = run("2026-12-14T21:05Z", "waiting_for_data")
    assert second["outcomes_added"] == 99 and second["outcomes_pending"] == 1
    assert len(read_archive(archive)) == 100
    if case in ("missed", "late_recovery"):
        missed = run("2026-12-15T14:30Z", "window_closed")
        assert missed["outcomes_pending"] == 1 and len(read_archive(archive)) == 100
        if case == "missed":
            feed = good
            assert run("2026-12-15T14:35Z", "window_closed")["outcomes_added"] == 1
        assert len(read_archive(archive)) == 100
        day = pd.Timestamp("2026-12-15")
        feed = pd.concat([feed, latest.assign(date=day)], ignore_index=True)
        next_start = run("2026-12-15T21:00Z", "waiting_for_data")
        if case == "late_recovery":
            assert next_start["J_plus_1"] == "2026-12-16"
            assert "AAPL" in next_start["history_issue"] and next_start["outcomes_pending"] == 1
            def redownload(symbols, start, end):
                if symbols == ["AAPL"]:
                    assert start == "2026-12-14" and end == "2026-12-16"
                    return latest[latest.ticker.eq("AAPL")].copy(), []
                return feed.copy(), []
            monkeypatch.setattr(dc, "fetch_prices", redownload)
            retry = run("2026-12-15T21:05Z", "waiting_for_data")
            assert retry["observed_sources"]["2026-12-14/AAPL"] == "Yahoo (requête ciblée)"
            assert retry["outcomes_pending"] == 0 and retry["confirmations"] == 1
            published = run("2026-12-15T21:10Z", "published")
            assert published["history_recovered"] == ["2026-12-14/AAPL"]
        else:
            published = run("2026-12-15T21:05Z", "published")
        assert published["J_plus_1"] == "2026-12-16"
        assert 'window_closed' in (tmp_path / "cycle_history/2026-12-15.jsonl").read_text(encoding="utf-8")
    else:
        published = run("2026-12-14T21:10Z", "published")
        assert published["outcomes_added"] == 1
        log = tmp_path / "cycle_history/2026-12-15.jsonl"
        entry = json.loads(log.read_text(encoding="utf-8").splitlines()[-1])
        assert entry["replacements"] == ({"AAPL": "fixture"} if case == "backup" else {})
        assert entry["observed_sources"]["2026-12-14/AAPL"] == ("fixture" if case == "backup" else "Yahoo")
    assert published["confirmations"] == 2 and set(published["index_closes"]) == {"sp500", "vix"}
    rows = read_archive(archive).set_index("signal_id")
    assert len(rows) == 200 and rows.index.is_unique
    assert rows.loc[original.index, "result_status"].eq("observed").all()
    cols = ["high_amplitude_score", "generated_at_utc", "archived_at_utc", "amplitude_threshold_q"]
    pd.testing.assert_frame_equal(original[cols], rows.loc[original.index, cols])
    run(f"{day:%Y-%m-%d}T22:00Z", "already_published")
    pd.testing.assert_frame_equal(rows, read_archive(archive).set_index("signal_id"))


def test_old_anomaly_outside_warmup_and_missing_recent_session(monkeypatch):
    bars = pd.read_parquet(SEED / "snapshot_2026-12-11/prices.parquet")
    dates = sorted(bars.date.unique())
    day = pd.Timestamp(dates[-1])
    symbols = bars.ticker.unique()
    levels = pd.DataFrame(dict(date=dates, sp500=6000., vix=20.))
    monkeypatch.setattr(dc, "fetch_market", lambda *args: levels)
    bars.loc[bars.date.eq(dates[0]), "high"] = -1
    levels.loc[0, "vix"] = -1
    previous = {}
    for minute in (0, 5):
        state = dict(J=str(day.date()), checked_at_utc=f"2026-12-11T21:{minute:02}:00Z")
        args = (bars, symbols, day, state, previous, pd.Timestamp(dates[0]), "2026-12-12")
        if not minute:
            with pytest.raises(dc.AwaitingQuotes, match="Confirmation"):
                dc._confirmed_inputs(*args)
            previous = dict(state, status="waiting_for_data")
        else:
            prices, market = dc._confirmed_inputs(*args)
            assert len(prices) == 6100 and len(market) == 61
    gap = bars[~bars.date.eq(dates[-4])]
    with pytest.raises(dc.AwaitingQuotes, match="61"):
        dc._confirmed_inputs(gap, *args[1:])


def test_banner_reports_actual_attempt(monkeypatch):
    from types import SimpleNamespace
    ops = Path(__file__).parent / "ops"
    monkeypatch.syspath_prepend(str(ops))
    monkeypatch.syspath_prepend(str(ROOT / "QuantPilot_Risk_AI"))
    from session_banner import waiting_details
    now = pd.Timestamp("2026-12-15T21:01Z")
    task = SimpleNamespace(next_run=now + pd.Timedelta(minutes=4), state="Ready")
    state = dict(status="waiting_for_data", reason="OHLCV · ACN")
    batch = ("2026-12-15", "2026-12-14", 100)
    lines = waiting_details(now, state, task, batch)
    assert "15/12/2026" in lines[0] and "ACN" in lines[1] and "21 h 05 UTC" in lines[2]
    assert "indisponible" in waiting_details(now, state, None, batch)[-1]


def test_overlapping_retry_arms_next_session(tmp_path, monkeypatch):
    ops = Path(__file__).parent / "ops"
    monkeypatch.syspath_prepend(str(ops))
    monkeypatch.syspath_prepend(str(ROOT / "QuantPilot_Risk_AI"))
    from nyse_schedule import plan
    status = {"J": "2026-12-15", "J_plus_1": "2026-12-16", "status": "window_closed"}
    (tmp_path / "daily_status.json").write_text(json.dumps(status))
    times, _ = plan(pd.Timestamp("2026-12-16T21:00:12Z"), tmp_path)
    assert times[:2] == [pd.Timestamp("2026-12-16T21:05Z"), pd.Timestamp("2026-12-17T21:00Z")]


def test_recheck_indices_requires_full_stable_data(monkeypatch):
    bars = pd.read_parquet(SEED / "snapshot_2026-12-11/prices.parquet")
    dates = sorted(bars.date.unique())
    day = pd.Timestamp(dates[-1])
    levels = pd.DataFrame(dict(date=dates, sp500=6000., vix=20.))
    start = pd.Timestamp(dates[0])
    retry = levels.copy()
    def market(begin, end):
        if begin == str(start.date()):
            return levels.iloc[:-1]
        return retry
    monkeypatch.setattr(dc, "fetch_market", market)
    previous = {}
    for minute in (0, 5, 10, 15):
        state = dict(J=str(day.date()), checked_at_utc=f"2026-12-11T21:{minute:02}:00Z")
        retry.loc[retry.date.eq(day), "vix"] = np.nan if not minute else 20.
        if minute == 10:
            retry.loc[retry.date.eq(dates[-2]), "sp500"] += 1
        args = (bars, bars.ticker.unique(), day, state, previous, start, "2026-12-12")
        if minute < 15:
            with pytest.raises(dc.AwaitingQuotes):
                dc._confirmed_inputs(*args)
            previous = dict(state, status="waiting_for_data")
        else:
            _, market_data = dc._confirmed_inputs(*args)
            assert state["market_retry"] and len(market_data) == 61


def test_probe_adjusts_prices_only_and_rejects_wrong_dates(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parent / "ops"))
    from check_eod import adjusted_bar
    row = dict(date="2026-12-15", open=20, high=22, low=18, close=20,
               adjusted_close=10, volume=123)
    bar = adjusted_bar([row], "AAPL", "2026-12-15").iloc[0]
    assert (bar.open, bar.high, bar.low, bar.close, bar.volume) == (10, 11, 9, 10, 123)
    with pytest.raises(ValueError):
        adjusted_bar([row], "AAPL", "2026-12-16")
    with pytest.raises(ValueError):
        adjusted_bar([dict(row, open=25)], "AAPL", "2026-12-15")


def test_unavailable_or_stale_retry_leaves_gap():
    dates = pd.Series(pd.to_datetime(["2026-12-14", "2026-12-15"]))
    bars = pd.DataFrame([dict(date=dates.iloc[1], ticker="DE", open=10., high=11.,
                              low=9., close=10., volume=1000)])
    def missing(*args):
        raise TimeoutError
    for retry in (missing, lambda *args: (bars, [])):
        state = {}
        result = dc.recover_history(bars, dates, ["DE"], dates.iloc[1], "2026-12-16", retry, state)
        pd.testing.assert_frame_equal(result, bars)
        assert "14/12/2026" in state["history_issue"]
        assert "history_recovered" not in state
