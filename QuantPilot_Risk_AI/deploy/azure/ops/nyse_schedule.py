"""Generate the systemd calendar from XNYS closes, with at most one pending retry."""
import json
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

import pandas as pd

if __name__ == "__main__":
    sys.path.insert(0, str(Path("/opt/quantamplitude/current/QuantPilot_Risk_AI").resolve()))
from risk_ai.session_calendar import _nyse_schedule, session_pair

INTERVAL = pd.Timedelta(minutes=5)
STATE = Path("/var/lib/quantamplitude/cycle")
DROPIN = Path("/etc/systemd/system/quantamplitude-cycle.timer.d/sessions.conf")


def plan(now, work, initial=False):
    now = pd.Timestamp(now).tz_convert("UTC")
    calendar = _nyse_schedule(now.year)
    closes = pd.to_datetime(calendar.close, utc=True)
    day = calendar.date[closes <= now].max()
    pair = session_pair(day)
    target = pair["target_date"].date().isoformat()
    closed = pair["signal_close_at_utc"]
    deadline = pair["target_open_at_utc"]
    # Keep future sessions armed even if the download or a later replan fails.
    future = list(closes[closes > now])
    if len(future) < 90:
        more = pd.to_datetime(_nyse_schedule(now.year+1).close, utc=True)
        future.extend(more[more > future[-1]])
    times = future[:90]
    assert times[0] == pair["target_close_at_utc"]
    archive = work / "daily_signals.sqlite3"
    issued = False
    if archive.is_file():
        with closing(sqlite3.connect(archive.as_uri()+"?mode=ro", uri=True, timeout=5)) as db:
            issued = db.execute("""SELECT 1 FROM signals
                WHERE json_extract(payload, '$.signal_kind')='prospective'
                AND substr(json_extract(payload, '$.target_date'),1,10)=? LIMIT 1""", (target,)).fetchone()
    state_file = work / "daily_status.json"
    state = json.loads(state_file.read_text()) if state_file.exists() else {}
    current = state.get("J") == day.date().isoformat() and state.get("J_plus_1") == target
    reason = "cloture XNYS"
    # At the opening the cycle records the missed window. After that,
    # retry only outstanding observations, never a late publication.
    waiting = current and state.get("status") == "waiting_for_data" and not issued
    pending = current and state.get("outcomes_pending", 0) > 0
    catchup = initial and not issued and (not current or state.get("status") == "error")
    # An old retry can finish after the next close. systemd coalesces starts
    # of the running oneshot, so explicitly catch the new session on the grid.
    crossed = bool(state.get("J")) and state["J"] < day.date().isoformat() and not issued
    if current and state.get("progressive") and state.get("retry_at_utc"):
        retry = max(pd.Timestamp(state["retry_at_utc"]), now.ceil("s") + pd.Timedelta(seconds=8))
        if now < deadline and state.get("unavailable"):
            retry = min(retry, deadline)
        if retry < times[0]:
            times.insert(0, retry)
            reason = "confirmation ciblée" if state.get("fast_tickers") else "reprise Yahoo"
        return times, reason
    if waiting or pending or catchup or crossed:
        retry = closed + ((now - closed) // INTERVAL + 1) * INTERVAL
        if retry < times[0]:
            times.insert(0, retry)
            reason = "relevé Yahoo" if not issued and retry < deadline else "résultats en attente"
    return times, reason


def write_timer(times, path):
    text = "[Timer]\nOnCalendar=\n" + "".join(
        at.strftime("OnCalendar=%Y-%m-%d %H:%M:%S UTC\n") for at in times)
    tmp = path.with_suffix(".new")
    tmp.write_text(text, encoding="ascii")
    tmp.chmod(0o644)
    tmp.replace(path)


if __name__ == "__main__":
    times, reason = plan(pd.Timestamp.now(tz="UTC"), STATE, "--install" in sys.argv)
    write_timer(times, DROPIN)
    print("Prochain cycle", times[0].isoformat(), reason, flush=True)
