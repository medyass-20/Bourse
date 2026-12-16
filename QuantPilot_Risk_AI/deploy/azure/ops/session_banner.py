"""Presentation of the last published NYSE batch on the Azure dashboard."""
import json
from datetime import datetime, timezone
from math import ceil

import pandas as pd
import streamlit as st

from risk_ai.cycle_schedule import countdown_label
from risk_ai.session_calendar import session_pair

MONTHS = ("janvier", "février", "mars", "avril", "mai", "juin", "juillet",
          "août", "septembre", "octobre", "novembre", "décembre")

def closing_message(now, close, running=False, error=None):
    if close is None:
        return "Clôture de la séance cible indisponible"
    if now >= close:
        if running:
            return "Traitement en cours"
        return error or "Séance clôturée · En attente des cours validés"
    minutes, seconds = divmod(ceil((close - now).total_seconds()), 60)
    hours, minutes = divmod(minutes, 60)
    days, hours = divmod(hours, 24)
    prefix = f"{days} j " if days else ""
    return f"Clôture de la séance cible dans {prefix}{hours:02d} h {minutes:02d} min {seconds:02d} s"

def target_close(target, source):
    pair = session_pair(source)
    if pair["target_date"] != pd.Timestamp(target):
        return None
    return pair["target_close_at_utc"]

def cycle_message(now, close, state, running, error):
    if error and not running:
        return error
    if close is not None and now < close:
        return "Prévisions publiées · " + closing_message(now, close)
    opening = state.get("target_open_at_utc")
    missed = state.get("status") == "window_closed" or (
        opening and now >= pd.Timestamp(opening) and state.get("status") == "waiting_for_data")
    if missed:
        target = pd.Timestamp(state["J_plus_1"])
        message = f"Publication manquée pour le {target:%d/%m/%Y}"
        if running:
            return message + " · Traitement en cours"
        if state.get("outcomes_pending"):
            return message + " · En attente des cours validés pour les résultats"
        return message
    if running:
        return "Traitement en cours"
    message = closing_message(now, close) if close is not None else "En attente des cours validés"
    if state.get("status") == "waiting_for_data" and state.get("confirmations") == 1:
        message += " · 1 relevé valide sur 2"
    return message


def waiting_details(now, state, schedule, batch):
    waiting = state.get("status") in ("waiting_for_data", "partial")
    if not waiting and not state.get("outcomes_pending"):
        return []
    lines = []
    if batch and (not state.get("progressive") or not state.get("published_count")):
        lines.append(f"Dernier lot disponible pour le {pd.Timestamp(batch[0]):%d/%m/%Y}")
    reason = state.get("reason") if waiting else state.get("outcome_reason")
    if reason:
        lines.append(reason)
    if schedule and schedule.state == "Running":
        return lines
    next_run = schedule.next_run if schedule else None
    if next_run and next_run > now:
        utc = pd.Timestamp(next_run).tz_convert("UTC")
        suffix = f" {utc.second:02d} s" if utc.second else ""
        lines.append(f"Prochaine tentative le {utc:%d/%m/%Y à %H h %M}{suffix} UTC")
    else:
        lines.append("Prochaine tentative indisponible")
    return lines


def progressive_banner(now, state, batch, stage, details, error):
    target = pd.Timestamp((stage or state)["J_plus_1"])
    current = batch and pd.Timestamp(batch[0]) == target
    count = batch[2] if current else 0
    same = state.get("J_plus_1") == str(target.date())
    missing = state.get("unavailable", {}) if same else {}
    opening = state.get("target_open_at_utc")
    closed = same and opening and now >= pd.Timestamp(opening)
    with st.container(border=True):
        st.markdown(f"**{count}/100 prévisions disponibles pour le {target.day} {MONTHS[target.month-1]} {target.year}**")
        if current:
            close = target_close(target, batch[1])
            if close and now < close:
                st.caption(closing_message(now, close))
                local = close.tz_convert("America/New_York")
                st.caption(f"Cours (J) du {pd.Timestamp(batch[1]):%d/%m/%Y} · Clôture NYSE (J+1) le "
                           f"{local:%d/%m/%Y à %H h %M} (New York)")
            else:
                st.caption("Séance clôturée · En attente de cours validés")
        elif batch:
            st.caption(f"Dernier lot disponible pour le {pd.Timestamp(batch[0]):%d/%m/%Y} · {batch[2]}/100")
        if stage:
            st.caption(stage["phase"])
        elif error:
            st.error(error)
        elif closed and count < 100:
            st.caption(f"{100-count} titres · Aucune prévision publiée pour cette séance")
        elif count < 100:
            st.caption("En attente de cours validés")
        if not stage and details:
            st.caption(" · ".join(line for line in details if not line.startswith("Dernier lot")))
        if count < 100 and len(missing) == 100 - count:
            with st.expander(f"Titres indisponibles ({len(missing)})"):
                for reason in sorted(set(missing.values())):
                    names = sorted(name for name, value in missing.items() if value == reason)
                    st.write(f"{reason} · {', '.join(names)}")


def show_banner(batch, schedule, feedback, status_path):
    now = datetime.now(timezone.utc)
    running = schedule is not None and schedule.state == "Running"
    try:
        state = json.loads(status_path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        state = {}
    except (OSError, ValueError):
        state = {"status": "error", "reason": "état du cycle illisible"}
    message = feedback() if not running else None
    error = message if message and message.startswith("Erreur du cycle") else None
    if state.get("status") == "error":
        error = "Erreur du cycle · " + state.get("reason", "état indisponible")
    stage = None
    if running:
        try:
            record = json.loads(status_path.with_name("daily_phase.json").read_text(encoding="utf-8"))
            if (not schedule.last_run or pd.Timestamp(record["started"]) >= schedule.last_run) and (
                    not state.get("checked_at_utc") or pd.Timestamp(record["started"]) > pd.Timestamp(state["checked_at_utc"])):
                stage = record
        except (KeyError, ValueError, OSError):
            pass
    details = waiting_details(now, state, schedule, batch)
    if state.get("progressive") or stage:
        progressive_banner(now, state, batch, stage, details, error)
        return
    with st.container(border=True):
        if batch is None:
            st.markdown("**Aucune prévision publiée**")
            st.caption(cycle_message(now, None, state, running, error))
            if details:
                st.caption(" · ".join(details))
            return
        target, source, count = batch
        date = pd.Timestamp(target)
        label = "prévision disponible" if count == 1 else "prévisions disponibles"
        st.markdown(f"**{count}/100 {label} pour le {date.day} {MONTHS[date.month - 1]}**")
        try:
            close = target_close(target, source)
        except (ValueError, OSError):
            close = None
        st.caption(cycle_message(now, close, state, running, error))
        if details:
            st.caption(" · ".join(details))
        if close is not None:
            local = close.tz_convert("America/New_York")
            st.caption(f"Cours (J) du {pd.Timestamp(source):%d/%m/%Y} · Clôture NYSE (J+1) le {local:%d/%m/%Y à %H h %M} (New York)")

@st.fragment(run_every=10)
def show_next_systemd_run(scheduled_cycle):
    _, detail = countdown_label(scheduled_cycle(), datetime.now(timezone.utc))
    st.caption(f"Prochain passage systemd · {detail}" if detail else "Prochain passage systemd indisponible")
