"""Read-only data adapters for the dashboard; no inference or archive mutation."""
from contextlib import closing
import json
from pathlib import Path
import sqlite3

import pandas as pd

from .signals import _decode

RISK_LABELS = {0: "Amplitude normale", 1: "Amplitude élevée"}
SIGNAL_KINDS = {"prospective": "Prospectif", "historical_replay": "Rejeu historique"}


def signal_table(signals, snapshot):
    table = signals.merge(snapshot[["ticker", "close", "trend"]], on="ticker", how="left", validate="one_to_one")
    table["predicted_label"] = table.predicted_class.map(RISK_LABELS)
    # Always show P(class=1), including for class 0. Never replace it with 1 - p.
    table["high_amplitude_score_pct"] = table.high_amplitude_score.mul(100)
    table["signal_status"] = table.signal_kind.map(SIGNAL_KINDS)
    return table[["ticker", "predicted_label", "high_amplitude_score_pct", "signal_date",
                  "target_date", "close", "signal_status", "trend"]]


def action_history(data, ticker, signal_date):
    return data.loc[data.ticker.eq(ticker) & data.date.le(pd.Timestamp(signal_date))].sort_values("date").tail(60)


def filter_signals(signals, tickers, classes):
    mask = pd.Series(True, index=signals.index)
    if tickers:
        mask &= signals.ticker.isin(tickers)
    if classes:
        mask &= signals.predicted_class.isin(classes)
    return signals.loc[mask].sort_values(["high_amplitude_score", "ticker"], ascending=[False, True])


def legacy_replay_signals(replay):
    """Keep original CSV fields; absent provenance stays explicitly unknown."""
    out = replay.copy()
    out["date"] = pd.to_datetime(out.date)
    out["signal_date"] = out.date
    out["target_date"] = pd.to_datetime(out.target_date)
    out["predicted_class"] = out.y_pred
    out["high_amplitude_score"] = out.score_high_amplitude
    out["amplitude_threshold_q"] = out.q
    out["signal_kind"] = "historical_replay"
    out["predicted_label"] = out.predicted_class.map(RISK_LABELS)
    out["observed_label"] = out.observed_class.map(RISK_LABELS)
    # These old reports do not carry the full inference contract. Do not substitute latest's metadata.
    if "decision_threshold" not in out:
        out["decision_threshold"] = float("nan")
    if "model_name" not in out:
        out["model_name"] = out["model"] if "model" in out else "Modèle du rapport de test"
    return out


def read_archive(path):
    """Use SQLite mode=ro: opening a screen must not create tables or update archives."""
    uri = Path(path).resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        records = []
        for signal_id, payload, archived_at, outcome in db.execute("""
            SELECT s.signal_id, s.payload, s.archived_at_utc, o.payload
            FROM signals s LEFT JOIN outcomes o ON s.signal_id = o.signal_id ORDER BY s.signal_id
        """):
            row = {**json.loads(payload), "signal_id": signal_id, "archived_at_utc": archived_at,
                   "result_status": "observed" if outcome else "pending"}
            if outcome:
                row.update(json.loads(outcome))
            records.append(row)
    return _decode(records)
