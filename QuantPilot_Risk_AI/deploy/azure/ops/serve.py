import json
import os
from datetime import datetime, timezone
from pathlib import Path
import runpy
import subprocess
import sys
from zoneinfo import ZoneInfo

base = Path("/opt/quantamplitude")
state = Path("/var/lib/quantamplitude")
release = (base / "current").resolve()
project = release / "QuantPilot_Risk_AI"
sys.path[:0] = [str(project), str(release)]

from risk_ai import batch_replay, cycle_schedule, home

zone = ZoneInfo("America/New_York")
timer = "quantamplitude-cycle.timer"
service = "quantamplitude-cycle.service"

def properties(unit, *names):
    command = ["systemctl", "show", "--no-pager", unit]
    for name in names:
        command.extend(("-p", name))
    result = subprocess.run(command, check=True, capture_output=True, text=True,
                            timeout=3, env={**os.environ, "LC_ALL": "C", "TZ": "UTC"})
    return dict(line.split("=", 1) for line in result.stdout.splitlines() if "=" in line)

def timestamp(text):
    try:
        parsed = datetime.strptime(text, "%a %Y-%m-%d %H:%M:%S UTC")
    except (TypeError, ValueError):
        return None
    return parsed.replace(tzinfo=timezone.utc).astimezone(zone)

def read_systemd_schedule():
    try:
        timer_data = properties(timer, "ActiveState", "NextElapseUSecRealtime")
        service_data = properties(service, "ActiveState", "ExecMainStartTimestamp")
    except (OSError, subprocess.SubprocessError):
        return None
    next_run = timestamp(timer_data.get("NextElapseUSecRealtime")) if timer_data.get("ActiveState") == "active" else None
    last_run = timestamp(service_data.get("ExecMainStartTimestamp"))
    state_name = "Running" if service_data.get("ActiveState") == "activating" else "Ready"
    return cycle_schedule.TaskSchedule(next_run, zone.key, state_name, last_run, None)

original_feedback = cycle_schedule.cycle_feedback

def systemd_feedback(_folder, schedule=None, since=None):
    message = original_feedback(state, schedule, since)
    try:
        details = properties(service, "Result", "ExecMainStatus", "ExecMainStartTimestamp")
    except (OSError, subprocess.SubprocessError):
        return message
    started = timestamp(details.get("ExecMainStartTimestamp"))
    if (details.get("Result") not in (None, "", "success")
            and started is not None and (since is None or started >= since)):
        if message and message.startswith("Erreur du cycle ·"):
            return message
        return f"Erreur du cycle systemd · {details['Result']} · code {details.get('ExecMainStatus', '?')}"
    return message.replace("Cours toujours attendus", "En attente des cours", 1) if message else None

cycle_schedule.read_task_schedule = read_systemd_schedule
cycle_schedule.cycle_feedback = systemd_feedback
batch_replay.year_archive = lambda year=2026: state / "history" / str(year) / "signals.sqlite3"

def historical_spec(runtime):
    directory = project / "reports/step6_final/demo"
    return {**runtime, "dataset": directory / "risk_dataset.parquet",
            "prices": directory / "prices.parquet", "archive": directory / "signals.sqlite3"}

home._historical_spec = historical_spec
profile = Path("/run/quantamplitude-streamlit/runtime.json")
config_file = release / "reports/qpai-local-followup/runtime_daily.json"
config = json.loads(config_file.read_text(encoding="utf-8"))
for field in ("dataset", "prices", "models", "reports"):
    config[field] = str((config_file.parent / config[field]).resolve())
config["archive"] = str(state / "cycle/daily_signals.sqlite3")
profile.write_text(json.dumps(config), encoding="utf-8")
launcher = project / "reports/step6_final/launch_app.py"
sys.argv = [str(launcher), "--serve", "--profile", str(profile), "--port", "8501"]
from streamlit.web import cli

dashboard = profile.with_name("dashboard.py")
subprocess.run([sys.executable, "-B", str(base / "ops/prepare_dashboard.py"),
                str(project / "app.py"), str(dashboard)], check=True)
run_streamlit = cli.main

def serve_runtime_dashboard():
    sys.argv[2] = str(dashboard)
    return run_streamlit()

cli.main = serve_runtime_dashboard
runpy.run_path(str(launcher), run_name="__main__")
