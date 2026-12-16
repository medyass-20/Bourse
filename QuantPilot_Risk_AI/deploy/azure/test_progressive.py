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


@pytest.mark.parametrize("case", ["full", "grow", "partial", "index", "limit", "changed", "missing_close"])
def test_progressive(tmp_path, monkeypatch, case):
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
    feed = good.copy()
    blocked = sorted(latest.ticker)[-10:]
    if case in ("partial", "grow"):
        feed.loc[feed.date.eq(day) & feed.ticker.isin(blocked), "high"] = 1.
    if case == "missing_close":
        feed.loc[feed.date.eq(day), ["open", "high", "low", "close"]] = np.nan
    calls = []

    def fetch(names, *args):
        calls.append(names)
        if case == "limit":
            raise RuntimeError("HTTP 429 Too Many Requests")
        return feed[feed.ticker.isin(names)].copy(), []

    monkeypatch.setattr(dc, "fetch_prices", fetch)
    revision = 0.

    def market(*args):
        dates = sorted(feed.date.unique())
        ix = np.arange(len(dates))
        df = pd.DataFrame(dict(date=dates, sp500=6000 + ix + np.sin(ix), vix=20 + .01 * ix))
        df.loc[df.date.eq(day), "vix"] += revision
        return df.drop(columns="vix") if case == "index" else df

    monkeypatch.setattr(dc, "fetch_market", market)

    def run(stamp, status):
        now = pd.Timestamp(stamp)
        monkeypatch.setattr(dc, "current_session", lambda: (now, day, session_pair(day)))
        monkeypatch.setattr(dc.inference, "_utc_now", lambda: now)
        state = dc.run(tmp_path, progressive=True)
        assert state["status"] == status, state.get("reason", state)
        return state

    first = run("2026-12-14T21:00Z", "waiting_for_data")
    assert first["outcomes_added"] == 0
    if case == "missing_close":
        assert first["published_count"] == 0 and first["outcomes_pending"] == 100
        assert set(first["unavailable"].values()) == {"Clôture Yahoo absente"}
        assert first["retry_at_utc"] == "2026-12-14T21:05:00+00:00"
        return
    if case == "limit":
        assert first["retry_at_utc"] == "2026-12-14T21:05:00+00:00"
        run("2026-12-14T21:01Z", "waiting_for_data")
        assert len(calls) == 1
        assert run("2026-12-14T21:05Z", "waiting_for_data")["retry_at_utc"] == "2026-12-14T21:15:00+00:00"
        return
    assert first["retry_at_utc"] == "2026-12-14T21:01:30+00:00"
    if case == "changed":
        revision = 1.
    if case in ("index", "changed"):
        res = run("2026-12-14T21:01:30Z", "waiting_for_data")
        assert res["published_count"] == 0 and res["outcomes_added"] == 100
        assert len(read_archive(archive)) == 100
        if case == "index":
            assert "VIX" in res["reason"]
        else:
            assert run("2026-12-14T21:06:30Z", "published")["published_count"] == 100
        return
    partial = case != "full"
    second = run("2026-12-14T21:01:30Z", "partial" if partial else "published")
    count = 90 if partial else 100
    assert len(calls[1]) == second["published_count"] == second["outcomes_added"] == count
    assert second["seconds_to_publication"] == 90
    rows = read_archive(archive).set_index("signal_id")
    cols = ["archived_at_utc", "generated_at_utc", "high_amplitude_score", "amplitude_threshold_q"]
    pd.testing.assert_frame_equal(original[cols], rows.loc[original.index, cols])
    if case == "grow":
        feed = good
        run("2026-12-14T21:06:30Z", "partial")
        assert calls[-1] == blocked
        assert run("2026-12-14T21:08Z", "published")["published_count"] == 100
        assert calls[-1] == blocked
    if case == "partial":
        assert run("2026-12-15T14:30Z", "window_closed")["published_count"] == 90
        day = pd.Timestamp("2026-12-15")
        feed = pd.concat([good, latest.assign(date=day)], ignore_index=True)
        run("2026-12-15T21:00Z", "waiting_for_data")
        result = run("2026-12-15T21:01:30Z", "published")
        assert result["outcomes_added"] == 100  # 10 late and 90 for the partial session
        assert result["published_count"] == 100
        observed = read_archive(archive).loc[lambda df: df.target_date.eq(day)]
        assert len(observed) == 90 and observed.result_status.eq("observed").all()
        assert observed.observed_class.eq(observed.observed_amplitude.ge(observed.amplitude_threshold_q)).all()
    current = read_archive(archive).set_index("signal_id")
    assert current.index.is_unique
    pd.testing.assert_frame_equal(rows[cols], current.loc[rows.index, cols])
    run(day.isoformat()[:10] + "T21:15Z", "already_published")
    pd.testing.assert_frame_equal(current, read_archive(archive).set_index("signal_id"))
