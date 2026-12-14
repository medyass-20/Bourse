"""Read the registered Windows schedule and the cycle's published run state."""
from dataclasses import dataclass
from datetime import date, datetime, timezone
import json
import math
import os
import subprocess


@dataclass(frozen=True)
class TaskSchedule:
    next_run: datetime | None
    zone: str
    state: str
    last_run: datetime | None
    exit_code: int | None


def _time(value):
    if isinstance(value, str):
        try:
            stamp = datetime.fromisoformat(value)
            return stamp if stamp.tzinfo is not None else None
        except ValueError:
            pass
    return None


def read_task_schedule():
    if os.name != "nt":
        return None
    script = r"""
    $ErrorActionPreference = 'Stop'
    [Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
    $task = Get-ScheduledTask -TaskName 'QuantAmplitude-DailyCycle' -TaskPath '\'
    $info = $task | Get-ScheduledTaskInfo
    function LocalTimestamp($value) {
        if ($value -and $value.Year -gt 2000) {
            $local = if ($value.Kind -eq [DateTimeKind]::Unspecified) {
                [datetime]::SpecifyKind($value, [DateTimeKind]::Local)
            } else { $value.ToLocalTime() }
            ([DateTimeOffset]$local).ToString('o')
        }
    }
    [pscustomobject]@{
        state = [string]$task.State
        next_run = LocalTimestamp $info.NextRunTime
        last_run = LocalTimestamp $info.LastRunTime
        exit_code = $info.LastTaskResult
        zone = (Get-TimeZone).Id
    } | ConvertTo-Json -Compress
    """
    try:
        proc = subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", script],
                              capture_output=True, encoding="utf-8", errors="replace", check=True, timeout=4,
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        result = json.loads(proc.stdout)
        state = result["state"]
        next_run = _time(result["next_run"]) if state in {"Ready", "Running", "Queued"} else None
        return TaskSchedule(next_run, result["zone"], state, _time(result["last_run"]), result["exit_code"])
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError):
        return None


def upcoming_run(schedule, now):
    run = schedule.next_run if schedule is not None else None
    return run if run is not None and run.astimezone(timezone.utc) > now.astimezone(timezone.utc) else None


def countdown_label(schedule, now):
    next_run = upcoming_run(schedule, now)
    if next_run is None:
        return "Prochain passage indisponible", None
    seconds = math.ceil((next_run.astimezone(timezone.utc) - now.astimezone(timezone.utc)).total_seconds())
    days, seconds = divmod(seconds, 86400)
    hours, seconds = divmod(seconds, 3600)
    minutes, seconds = divmod(seconds, 60)
    prefix = f"{days} j " if days else ""
    offset = next_run.strftime("%z")
    detail = f"{next_run:%d/%m/%Y à %H:%M:%S} · {schedule.zone} (UTC{offset[:3]}:{offset[3:]})"
    return f"Prochain passage dans {prefix}{hours:02d} h {minutes:02d} min {seconds:02d} s", detail


def _read_json(path):
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def cycle_feedback(folder, schedule=None, since=None):
    state = _read_json(folder / "cycle/daily_status.json")
    journal = _read_json(folder / "logs/last-run.json")
    candidates = []
    for started, written, record in [
        (_time(state.get("checked_at_utc")), _time(state.get("checked_at_utc")), state),
        (_time(journal.get("started_at_utc")), _time(journal.get("finished_at_utc")), journal),
    ]:
        if started is not None and (since is None or started >= since):
            candidates.append((written or started, record))

    message = None
    if candidates:
        _, record = max(candidates, key=lambda item: item[0])
        nested = record.get("cycle")
        cycle = nested if isinstance(nested, dict) else record
        status = "error" if record.get("exit_code") not in (None, 0) else record.get("status")
        message = {
            "published": "Lot publié",
            "already_published": "Lot déjà publié",
            "waiting_for_data": "Cours toujours attendus",
            "error": "Erreur du cycle",
            "window_closed": "Fenêtre de publication fermée",
        }.get(status)
        if message and status in {"published", "already_published"}:
            try:
                target = date.fromisoformat(cycle.get("J_plus_1", ""))
            except (TypeError, ValueError):
                pass
            else:
                message += f" · cible du {target:%d/%m/%Y}"
        if message and record.get("reason"):
            message += f" · {record['reason']}"
    if (schedule is not None and schedule.last_run is not None
            and (since is None or schedule.last_run >= since)
            and schedule.state != "Running"
            and schedule.exit_code not in (None, 0)
            and not 0x41300 <= schedule.exit_code <= 0x41308):
        failed = f"Erreur du Planificateur Windows · code {schedule.exit_code}"
        return f"{message} · {failed}" if message else failed
    if message is None and since is not None:
        return "Cycle en cours" if schedule and schedule.state == "Running" else "État du passage en attente"
    return message
