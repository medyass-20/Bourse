"""NYSE session dates and UTC boundaries, independent of future price availability."""
from functools import lru_cache

import pandas as pd


class CalendarCoverageError(ValueError):
    pass


def session_date(value):
    try:
        day = pd.Timestamp(value)
        if pd.isna(day) or day.tzinfo is not None or day != day.normalize():
            raise ValueError("date de séance sans heure ni fuseau attendue")
    except (ValueError, TypeError) as exc:
        raise ValueError(f"Date de séance invalide: {value}") from exc
    return day


def utc_timestamp(value):
    timestamp = pd.Timestamp(value)
    if pd.isna(timestamp) or timestamp.tzinfo is None:
        raise ValueError("Horodatage explicite avec fuseau requis.")
    return timestamp.tz_convert("UTC")


@lru_cache(maxsize=32)
def _nyse_schedule(year):
    try:
        import exchange_calendars as xc
    except ImportError as exc:
        raise ImportError("Installer les requirements Risk AI (exchange-calendars), ou fournir un calendrier explicite.") from exc
    cal = xc.get_calendar("XNYS", start=f"{year - 1}-12-01", end=f"{year + 1}-02-01")
    return pd.DataFrame({"date": cal.sessions.tz_localize(None),
                         "open": cal.opens.to_numpy(), "close": cal.closes.to_numpy()})


def session_pair(signal_date, calendar=None):
    """An explicit calendar must include both J and its next session; never extrapolate it."""
    day = session_date(signal_date)
    schedule = (_nyse_schedule(day.year) if calendar is None else calendar).copy()
    if not {"date", "open", "close"}.issubset(schedule.columns) or schedule.empty:
        raise CalendarCoverageError("Calendrier insuffisant: colonnes date/open/close requises.")
    schedule["date"] = schedule.date.map(session_date)
    for col in ["open", "close"]:
        schedule[col] = pd.to_datetime(schedule[col].map(utc_timestamp), utc=True)
    if (schedule.date.duplicated().any() or not schedule.open.lt(schedule.close).all()
            or not schedule.open.dt.tz_convert("America/New_York").dt.tz_localize(None).dt.normalize().eq(schedule.date).all()
            or not schedule.close.dt.tz_convert("America/New_York").dt.tz_localize(None).dt.normalize().eq(schedule.date).all()):
        raise ValueError("Calendrier incohérent: dates dupliquées ou bornes de séance invalides.")
    schedule = schedule.sort_values("date").reset_index(drop=True)
    indices = schedule.index[schedule.date.eq(day)]
    if not len(indices):
        raise CalendarCoverageError(f"La date {day.date()} est hors des séances couvertes par le calendrier.")
    pos = indices[0]
    if pos + 1 == len(schedule):
        raise CalendarCoverageError(f"Calendrier insuffisant: prochaine séance après {day.date()} non couverte.")
    signal, target = schedule.iloc[pos], schedule.iloc[pos + 1]
    if signal.close >= target.open:
        raise ValueError("Calendrier incohérent: séances qui se chevauchent.")
    return {"target_date": target.date, "signal_close_at_utc": signal.close,
            "target_open_at_utc": target.open, "target_close_at_utc": target.close}
