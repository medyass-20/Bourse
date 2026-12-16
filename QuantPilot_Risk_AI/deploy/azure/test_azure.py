"""Exercise the generated dashboard and Azure ingestion adapter offline."""
from contextlib import closing
import hashlib
import io
import json
from pathlib import Path
import runpy
import shutil
import sqlite3
import subprocess
import sys

import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

OPS = Path(__file__).resolve().parent / "ops"
PROJECT = OPS.parents[2]
ROOT = PROJECT.parent


def test_nyse_banner(monkeypatch):
    monkeypatch.syspath_prepend(str(PROJECT))
    monkeypatch.syspath_prepend(str(OPS))
    from session_banner import closing_message, target_close

    assert target_close("2026-11-26", "2026-11-25") is None
    assert target_close("2026-11-27", "2026-11-25") == pd.Timestamp("2026-11-27T18:00Z")
    close = target_close("2026-12-15", "2026-12-14")
    assert close == pd.Timestamp("2026-12-15T21:00Z")
    assert closing_message(close - pd.Timedelta(seconds=1), close).endswith("00 h 00 min 01 s")
    assert closing_message(close, close) == "Séance clôturée · En attente des cours validés"
    assert closing_message(close, close, running=True) == "Traitement en cours"
    assert closing_message(close, close, error="Erreur du cycle") == "Erreur du cycle"


def test_source_correction_is_narrow(monkeypatch):
    monkeypatch.chdir(ROOT)
    monkeypatch.setattr(sys, "path", sys.path.copy())
    correct = runpy.run_path(str(OPS / "cycle-entry.py"))["correct_incident_bar"]
    from QuantPilot_Risk_AI.risk_ai.input_validation import normalize_prices

    frame = pd.DataFrame([dict(ticker="DE", date=pd.Timestamp("2026-12-14"), open=636.5,
                               high=633.79998779296875, low=622.3499755859375,
                               close=626.1199951171875, volume=982056)])
    adjusted = correct(frame)
    pd.testing.assert_frame_equal(adjusted, frame.assign(high=636.5))
    normalize_prices(adjusted)
    for other in [frame.assign(ticker="AAPL"), frame.assign(date=pd.Timestamp("2026-12-15")),
                  frame.assign(high=630.)]:
        pd.testing.assert_frame_equal(correct(other), other)
        with pytest.raises(ValueError, match="OHLC"):
            normalize_prices(correct(other))


def test_generated_dashboard_target_and_export(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(PROJECT))
    monkeypatch.syspath_prepend(str(OPS))
    dashboard = tmp_path / "dashboard.py"
    subprocess.run([sys.executable, str(OPS / "prepare_dashboard.py"),
                    str(PROJECT / "app.py"), str(dashboard)], check=True)
    print("Dashboard SHA256", hashlib.sha256(dashboard.read_text(encoding="utf-8").encode()).hexdigest())
    archive = tmp_path / "daily_signals.sqlite3"
    shutil.copyfile(ROOT / "reports/qpai-prospective-2026-12-14/prospective/signals.sqlite3", archive)
    profile = tmp_path / "runtime.json"
    profile.write_text(json.dumps({"archive": archive.name, "daily_followup": True}), encoding="utf-8")
    monkeypatch.setenv("QUANTPILOT_RUNTIME_CONFIG", str(profile))
    captures = []
    original = st.download_button

    def capture(label, data, *args, **kwargs):
        if label == "Exporter le tableau CSV":
            captures.append(pd.read_csv(io.BytesIO(data)))
        return original(label, data, *args, **kwargs)

    def append_test_target(day, target):
        with closing(sqlite3.connect(archive)) as db, db:
            payload, = db.execute("SELECT payload FROM signals LIMIT 1").fetchone()
            row = dict(json.loads(payload), date=day, signal_date=day, target_date=target)
            db.execute("INSERT INTO signals VALUES (?, ?, ?)",
                       ("test-" + target, json.dumps(row), day + "T22:30:00Z"))

    monkeypatch.setattr(st, "download_button", capture)
    append_test_target("2026-12-14", "2026-12-15")
    app = AppTest.from_file(str(dashboard), default_timeout=60)
    app.session_state["dashboard_view"] = "Prévisions vs résultats observés"
    app.session_state["comparison_sources"] = ["Suivi quotidien"]
    app.session_state["comparison_date_mode"] = "Plusieurs séances"
    app.run()
    key = "comparison_target_dates_iso"

    def check(day, count):
        assert not app.exception and not app.error
        assert app.multiselect(key=key).value == [day + "/12/2026"]
        table = app.dataframe[0].value
        assert len(table) == len(captures[-1]) == count
        assert set(table.target_date.dt.strftime("%Y-%m-%d")) == set(captures[-1].target_date) == {"2026-12-" + day}
        sessions, evaluated, _, _, pending = [int(m.value) for m in app.metric[:5]]
        assert [int(m.value) for m in app.metric[5:7]] == [count, 100 - count]
        assert sessions == 1 and evaluated + pending == count
        assert app.dataframe[1].value.to_numpy().sum() == evaluated

    check("15", 1)
    app.multiselect(key=key).set_value(["14/12/2026"]).run()
    check("14", 100)
    append_test_target("2026-12-15", "2026-12-16")
    app.run()
    assert "16/12/2026" in app.multiselect(key=key).options
    check("14", 100)
    app.multiselect(key=key).set_value(["15/12/2026"]).run()
    check("15", 1)


def test_two_consecutive_samples(monkeypatch):
    from QuantPilot_Risk_AI.risk_ai import daily_cycle as cycle

    day = pd.Timestamp("2026-12-15")
    tickers = [f"T{i}" for i in range(100)]
    bars = pd.DataFrame(dict(ticker=tickers, date=day, open=9, high=10, low=8, close=9, volume=900))
    indices = pd.DataFrame([dict(date=day, sp500=6000., vix=20.)])
    monkeypatch.setattr(cycle, "fetch_market", lambda *a: indices.copy())
    previous = {}

    def sample(minute, data, expected):
        nonlocal previous
        now = pd.Timestamp("2026-12-15T21:00Z") + pd.Timedelta(minutes=minute)
        state = dict(J="2026-12-15", checked_at_utc=now.isoformat(), confirmations=0)
        try:
            cycle._confirmed_inputs(data, tickers, day, state, previous, day, "2026-12-16")
        except cycle.AwaitingQuotes:
            state["status"] = "waiting_for_data"
            assert expected < 2
        else:
            assert expected == 2
        assert state["confirmations"] == expected
        previous = state

    sample(0, bars.iloc[:-1], 0)
    sample(5, bars, 1)
    sample(6, bars, 1)
    sample(10, bars.assign(low=11), 0)
    sample(15, bars, 1)
    indices.loc[0, "vix"] = float("nan")
    sample(20, bars, 0)
    indices.loc[0, "vix"] = 20
    sample(25, bars, 1)
    indices.loc[0, "sp500"] += 1
    sample(30, bars, 1)
    bars.loc[0, "volume"] += 1
    sample(35, bars, 1)
    sample(45, bars, 1)
    sample(50, bars.iloc[::-1], 2)


def test_retry_calendar(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(PROJECT))
    monkeypatch.syspath_prepend(str(OPS))
    from nyse_schedule import plan
    from session_banner import cycle_message

    def next_run(now, expected):
        times, _ = plan(pd.Timestamp(now), tmp_path)
        assert times[0] == pd.Timestamp(expected)
        assert times == sorted(set(times))

    next_run("2026-11-26T21:00Z", "2026-11-27T18:00Z")
    next_run("2026-03-06T21:01Z", "2026-03-09T20:00Z")
    state = dict(J="2026-12-15", J_plus_1="2026-12-16", target_open_at_utc="2026-12-16T14:30Z",
                 status="waiting_for_data", confirmations=1, outcomes_pending=100)
    path = tmp_path / "daily_status.json"
    path.write_text(json.dumps(state))
    next_run("2026-12-15T21:00:20Z", "2026-12-15T21:05Z")
    next_run("2026-12-16T14:26Z", "2026-12-16T14:30Z")
    message = cycle_message(pd.Timestamp("2026-12-16T14:30Z"), pd.Timestamp("2026-12-15T21:00Z"),
                            state, False, None)
    assert "Publication manquée pour le 16/12/2026" in message
    state.update(status="window_closed", outcomes_pending=1)
    path.write_text(json.dumps(state))
    next_run("2026-12-16T14:31Z", "2026-12-16T14:35Z")
    state["outcomes_pending"] = 0
    path.write_text(json.dumps(state))
    next_run("2026-12-16T14:36Z", "2026-12-16T21:00Z")
    state.update(status="partial", progressive=True, retry_at_utc="2026-12-15T21:01:30Z",
                 unavailable={"AAPL": "cours manquants"})
    path.write_text(json.dumps(state))
    next_run("2026-12-15T21:00:20Z", "2026-12-15T21:01:30Z")
    state.update(retry_at_utc="2026-12-16T14:35Z")
    path.write_text(json.dumps(state))
    next_run("2026-12-16T14:29Z", "2026-12-16T14:30Z")
