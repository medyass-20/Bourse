"""Presentation of the last published NYSE batch on the Azure dashboard."""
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
            return "Mise à jour en cours"
        return error or "Séance clôturée · En attente des cours définitifs"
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

def show_banner(batch, schedule, feedback):
    now = datetime.now(timezone.utc)
    running = schedule is not None and schedule.state == "Running"
    with st.container(border=True):
        if batch is None:
            st.markdown("**Aucune prévision publiée**")
            if running:
                st.caption("Mise à jour en cours")
            else:
                message = feedback()
                if message:
                    st.caption(message)
            return
        target, source, count = batch
        date = pd.Timestamp(target)
        label = "prévision disponible" if count == 1 else "prévisions disponibles"
        st.markdown(f"**{count} {label} pour le {date.day} {MONTHS[date.month - 1]}**")
        try:
            close = target_close(target, source)
        except (ValueError, OSError):
            close = None
        error = None
        if close is not None and now >= close and not running:
            message = feedback()
            if message and message.startswith("Erreur du cycle"):
                error = message
        st.caption(closing_message(now, close, running, error))
        if close is not None:
            local = close.tz_convert("America/New_York")
            st.caption(f"Cours (J) du {pd.Timestamp(source):%d/%m/%Y} · Clôture NYSE (J+1) le {local:%d/%m/%Y à %H h %M} (New York)")

@st.fragment(run_every=10)
def show_next_systemd_run(scheduled_cycle):
    _, detail = countdown_label(scheduled_cycle(), datetime.now(timezone.utc))
    st.caption(f"Prochain passage systemd · {detail}" if detail else "Prochain passage systemd indisponible")
