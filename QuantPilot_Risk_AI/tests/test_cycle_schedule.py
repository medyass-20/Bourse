from datetime import datetime
import json
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from zoneinfo import ZoneInfo

from risk_ai import cycle_schedule
from risk_ai.batch_replay import target_sessions
from risk_ai.cycle_schedule import TaskSchedule, countdown_label, cycle_feedback, read_task_schedule


def stamp(value):
    return datetime.fromisoformat(value)


class CountdownTests(unittest.TestCase):
    def test_friday_evening_and_weekend_use_registered_windows_occurrence(self):
        friday = TaskSchedule(stamp("2026-12-11T22:30:00+00:00"), "GMT Standard Time", "Ready", None, None)
        monday = TaskSchedule(stamp("2026-12-14T07:30:00+00:00"), "GMT Standard Time", "Ready", None, None)
        self.assertEqual(countdown_label(friday, stamp("2026-12-11T22:29:59+00:00")),
                         ("Prochain passage dans 00 h 00 min 01 s",
                          "11/12/2026 à 22:30:00 · GMT Standard Time (UTC+00:00)"))
        self.assertEqual(countdown_label(monday, stamp("2026-12-11T22:35:00+00:00"))[0],
                         "Prochain passage dans 2 j 08 h 55 min 00 s")
        self.assertEqual(countdown_label(monday, stamp("2026-12-12T12:00:00+00:00"))[0],
                         "Prochain passage dans 1 j 19 h 30 min 00 s")

    def test_nyse_holiday_keeps_passage_returned_by_scheduler(self):
        self.assertEqual(target_sessions("2026-11-26", "2026-11-26"), [])
        windows_passage = TaskSchedule(stamp("2026-11-26T07:30:00+00:00"), "GMT Standard Time",
                                       "Ready", None, None)
        title, detail = countdown_label(windows_passage, stamp("2026-11-25T22:30:00+00:00"))
        self.assertEqual(title, "Prochain passage dans 09 h 00 min 00 s")
        self.assertIn("26/11/2026 à 07:30:00", detail)

    def test_new_york_spring_and_fall_use_elapsed_time_and_target_offset(self):
        ny = ZoneInfo("America/New_York")
        for friday, monday, duration, offset in [
            (datetime(2026, 3, 6, 22, 30, tzinfo=ny), datetime(2026, 3, 9, 7, 30, tzinfo=ny), "2 j 08 h", "UTC-04:00"),
            (datetime(2026, 10, 30, 22, 30, tzinfo=ny), datetime(2026, 11, 2, 7, 30, tzinfo=ny), "2 j 10 h", "UTC-05:00"),
        ]:
            with self.subTest(next_run=monday):
                schedule = TaskSchedule(monday, "Eastern Standard Time", "Ready", None, None)
                title, detail = countdown_label(schedule, friday)
                self.assertEqual(title, f"Prochain passage dans {duration} 00 min 00 s")
                self.assertIn(offset, detail)
        before = datetime(2026, 11, 1, 1, 50, tzinfo=ny, fold=0)
        after = datetime(2026, 11, 1, 1, 15, tzinfo=ny, fold=1)
        schedule = TaskSchedule(after, "Eastern Standard Time", "Ready", None, None)
        self.assertEqual(countdown_label(schedule, before)[0], "Prochain passage dans 00 h 25 min 00 s")

    def test_live_reader_uses_task_state_and_reports_unavailable(self):
        payload = {"state": "Ready", "zone": "GMT Standard Time", "last_run": None,
                   "exit_code": 0, "next_run": "2026-12-14T22:30:00.0000000+00:00"}
        with (
            patch.object(cycle_schedule, "os", SimpleNamespace(name="nt")),
            patch.object(cycle_schedule.subprocess, "run") as run,
        ):
            run.return_value.stdout = json.dumps(payload)
            self.assertEqual(read_task_schedule().next_run, stamp(payload["next_run"]))
            command = run.call_args.args[0][-1]
            self.assertIn("Get-ScheduledTaskInfo", command)
            self.assertIn("QuantAmplitude-DailyCycle", command)
            run.return_value.stdout = json.dumps({**payload, "state": "Disabled"})
            disabled = read_task_schedule()
            run.side_effect = subprocess.CalledProcessError(1, [])
            self.assertIsNone(read_task_schedule())
        now = stamp("2026-12-14T21:00:00Z")
        for schedule in (None, disabled, TaskSchedule(now, "UTC", "Ready", None, None)):
            self.assertEqual(countdown_label(schedule, now), ("Prochain passage indisponible", None))


class CycleFeedbackTests(unittest.TestCase):
    def setUp(self):
        self.work = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.due = stamp("2026-12-14T22:30:00Z")
        (self.work / "cycle").mkdir()
        (self.work / "logs").mkdir()

    def write_state(self, status, time="2026-12-14T22:30:03Z", **fields):
        payload = {"status": status, "checked_at_utc": time, **fields}
        (self.work / "cycle/daily_status.json").write_text(json.dumps(payload), encoding="utf-8")

    def test_expiry_ignores_previous_pass_then_shows_waiting_published_and_error(self):
        self.write_state("published", "2026-12-14T12:30:00Z", J_plus_1="2026-12-14")
        self.assertEqual(cycle_feedback(self.work, since=self.due), "État du passage en attente")
        running = TaskSchedule(None, "UTC", "Running", self.due, 0x41301)
        self.assertEqual(cycle_feedback(self.work, running, since=self.due), "Cycle en cours")
        self.write_state("waiting_for_data", reason="Cours des actions indisponibles pour J.")
        self.assertIn("Cours toujours attendus", cycle_feedback(self.work, since=self.due))
        self.write_state("published", J_plus_1="2026-12-15")
        self.assertEqual(cycle_feedback(self.work, since=self.due), "Lot publié · cible du 15/12/2026")
        self.write_state("error", reason="Modèle indisponible")
        self.assertEqual(cycle_feedback(self.work, since=self.due), "Erreur du cycle · Modèle indisponible")

    def test_wrapper_failure_before_cycle_and_task_error_are_visible(self):
        self.write_state("already_published", "2026-12-14T12:30:00Z", J_plus_1="2026-12-14")
        failed = TaskSchedule(None, "UTC", "Ready", self.due, 1)
        self.assertEqual(cycle_feedback(self.work, failed, self.due), "Erreur du Planificateur Windows · code 1")
        journal = {"started_at_utc": self.due.isoformat(), "finished_at_utc": "2026-12-14T22:30:05Z",
                   "status": "error", "exit_code": 1, "reason": "Python introuvable"}
        (self.work / "logs/last-run.json").write_text(json.dumps(journal), encoding="utf-8-sig")
        self.assertEqual(cycle_feedback(self.work, since=self.due), "Erreur du cycle · Python introuvable")
