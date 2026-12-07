"""Immutable signal ledger and separately recorded outcomes. No training or ingestion."""
import argparse
from contextlib import closing
import hashlib
import json
from pathlib import Path
import re
import sqlite3

import numpy as np
import pandas as pd

from . import inference
from .config import FEATURES, MARKET_PATH, PRICES_PATH, PROJECT_DIR
from .input_validation import normalize_prices
from .session_calendar import session_pair, utc_timestamp

DEFAULT_ARCHIVE_PATH = PROJECT_DIR / "signals" / "signals.sqlite3"
SIGNAL_FIELDS = ["date", "signal_date", "target_date", "ticker", "predicted_class",
    "high_amplitude_score", "amplitude_threshold_q", "decision_threshold", "model_name",
    "model_version", "model_sha256", "generated_at_utc", "signal_kind", "features_sha256",
    "signal_close_at_utc", "target_open_at_utc", "target_close_at_utc"]
DATE_FIELDS = ["date", "signal_date", "target_date"]
TIME_FIELDS = ["generated_at_utc", "archived_at_utc", "signal_close_at_utc",
               "target_open_at_utc", "target_close_at_utc", "observed_at_utc"]


def _json(value):
    def encode(v):
        if isinstance(v, pd.Timestamp):
            return v.isoformat()
        if isinstance(v, np.generic):
            return v.item()
        raise TypeError(f"Type non sérialisable: {type(v)}")
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False, default=encode)


def _id(row):
    key = [str(pd.Timestamp(row["date"]).date()), str(pd.Timestamp(row["target_date"]).date()),
           row["ticker"], row["signal_kind"], row["model_sha256"]]
    return hashlib.sha256(_json(key).encode()).hexdigest()


def _connect(path):
    path = Path(path or DEFAULT_ARCHIVE_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=30)
    db.execute("PRAGMA foreign_keys = ON")
    db.executescript("""
        CREATE TABLE IF NOT EXISTS signals (
            signal_id TEXT PRIMARY KEY, payload TEXT NOT NULL, archived_at_utc TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS outcomes (
            signal_id TEXT PRIMARY KEY REFERENCES signals(signal_id), payload TEXT NOT NULL);
        CREATE TRIGGER IF NOT EXISTS signals_no_update BEFORE UPDATE ON signals
            BEGIN SELECT RAISE(ABORT, 'immutable signal'); END;
        CREATE TRIGGER IF NOT EXISTS signals_no_delete BEFORE DELETE ON signals
            BEGIN SELECT RAISE(ABORT, 'immutable signal'); END;
        CREATE TRIGGER IF NOT EXISTS outcomes_no_update BEFORE UPDATE ON outcomes
            BEGIN SELECT RAISE(ABORT, 'immutable outcome'); END;
        CREATE TRIGGER IF NOT EXISTS outcomes_no_delete BEFORE DELETE ON outcomes
            BEGIN SELECT RAISE(ABORT, 'immutable outcome'); END;
    """)
    return db


def _decode(rows):
    frame = pd.DataFrame(rows)
    for col in DATE_FIELDS:
        if col in frame:
            frame[col] = pd.to_datetime(frame[col], format="mixed")
    for col in TIME_FIELDS:
        if col in frame:
            frame[col] = pd.to_datetime(frame[col], utc=True, format="mixed")
    ordered = [c for c in [*SIGNAL_FIELDS, "signal_id", "archived_at_utc"] if c in frame]
    return frame[[*ordered, *[c for c in frame.columns if c not in ordered]]]


def _get(db, signal_id):
    stored = db.execute("SELECT payload, archived_at_utc FROM signals WHERE signal_id = ?", (signal_id,)).fetchone()
    if stored is None:
        return None
    return {**json.loads(stored[0]), "signal_id": signal_id, "archived_at_utc": stored[1]}


def read_signals(archive_path=None, *, with_results=False):
    path = Path(archive_path or DEFAULT_ARCHIVE_PATH)
    if not path.is_file():
        return pd.DataFrame()
    with closing(_connect(path)) as db:
        rows = []
        for signal_id, payload, archived_at in db.execute("SELECT signal_id, payload, archived_at_utc FROM signals ORDER BY signal_id"):
            row = {**json.loads(payload), "signal_id": signal_id, "archived_at_utc": archived_at}
            if with_results:
                result = db.execute("SELECT payload FROM outcomes WHERE signal_id = ?", (signal_id,)).fetchone()
                row["result_status"] = "observed" if result else "pending"
                if result:
                    row.update(json.loads(result[0]))
            rows.append(row)
    return _decode(rows)


def archive_signals(signals, archive_path=None, *, calendar=None):
    """Atomically insert a batch, or return identical originals including their timestamps."""
    if signals.empty or not set(SIGNAL_FIELDS).issubset(signals.columns):
        raise ValueError("Contrat de signal incomplet ou vide.")
    payloads = signals[SIGNAL_FIELDS].to_dict("records")
    ids = [_id(row) for row in payloads]
    if len(set(ids)) != len(ids):
        raise ValueError("Signaux dupliqués dans le lot.")
    output = []
    new_prospective_deadlines = []
    contexts = {}
    with closing(_connect(archive_path)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        for signal_id, row in zip(ids, payloads):
            existing = _get(db, signal_id)
            if existing is not None:
                # Generation time changes on a retry; all other contents must agree.
                fields = [k for k in SIGNAL_FIELDS if k != "generated_at_utc"]
                if _json({k: existing[k] for k in fields}) != _json({k: row[k] for k in fields}):
                    raise ValueError("Conflit: signal déjà archivé avec un contenu différent.")
                output.append(existing)
                continue
            day = pd.Timestamp(row["date"])
            if day not in contexts:
                contexts[day] = session_pair(day, calendar)
            expected = contexts[day]
            # Read the clock after acquiring the write lock, not before a possible wait.
            now = inference._utc_now()
            score, q, threshold = (float(row[k]) for k in ["high_amplitude_score", "amplitude_threshold_q", "decision_threshold"])
            if (not np.isfinite([score, q, threshold]).all() or not 0 <= score <= 1 or q <= 0
                    or not 0 <= threshold <= 1 or row["predicted_class"] not in (0, 1)
                    or row["predicted_class"] != int(score >= threshold)
                    or not row["model_name"] or not row["model_version"]
                    or not all(re.fullmatch("[0-9a-f]{64}", row[k]) for k in ["model_sha256", "features_sha256"])):
                raise ValueError("Classe, score ou identité du modèle invalide dans le signal.")
            if pd.Timestamp(row["signal_date"]) != pd.Timestamp(row["date"]):
                raise ValueError("Dates de signal incompatibles.")
            for key, value in expected.items():
                if pd.Timestamp(row[key]) != value:
                    raise ValueError(f"Calendrier incompatible avec le signal: {key}.")
            generated = utc_timestamp(row["generated_at_utc"])
            if not expected["signal_close_at_utc"] <= generated <= now:
                raise ValueError("Horodatage de génération invalide ou séance du signal non terminée.")
            if row["signal_kind"] not in ("prospective", "historical_replay"):
                raise ValueError("Type de signal invalide.")
            if row["signal_kind"] == "prospective" and not generated <= now < expected["target_open_at_utc"]:
                raise ValueError("Archivage prospectif refusé: génération et archivage doivent précéder l'ouverture cible.")
            if row["signal_kind"] == "prospective":
                new_prospective_deadlines.append(expected["target_open_at_utc"])
            db.execute("INSERT INTO signals VALUES (?, ?, ?)", (signal_id, _json(row), now.isoformat()))
            output.append({**row, "signal_id": signal_id, "archived_at_utc": now})
        if new_prospective_deadlines and inference._utc_now() >= min(new_prospective_deadlines):
            raise ValueError("Archivage prospectif refusé: ouverture cible atteinte avant validation du lot.")
    return _decode(output)


def issue_signals(frame, bundle, metadata, signal_date=None, *, archive_path=None, calendar=None, signal_kind=None):
    """Reuse identical stored inputs before predicting, including retries after target open."""
    x, context = inference._input_context(frame, bundle, metadata, signal_date, calendar)
    kind = signal_kind or ("prospective" if inference._utc_now() < context["target_open_at_utc"] else "historical_replay")
    if kind not in ("prospective", "historical_replay"):
        raise ValueError("Type de signal invalide.")
    path = Path(archive_path or DEFAULT_ARCHIVE_PATH)
    fingerprints = inference._feature_hashes(x)
    if path.is_file():
        with closing(_connect(path)) as db:
            for candidate in ([signal_kind] if signal_kind else ["prospective", "historical_replay"]):
                existing = []
                requested = pd.DataFrame({**context, "ticker": frame.ticker,
                    "features_sha256": fingerprints, "signal_kind": candidate})
                for row in requested.to_dict("records"):
                    stored = _get(db, _id(row))
                    if stored:
                        if _json({k: stored[k] for k in row}) != _json(row):
                            raise ValueError("Conflit: les entrées ou métadonnées du signal archivé ont changé.")
                        existing.append(stored)
                if len(existing) == len(requested):
                    return _decode(existing)
    generated = inference.predict_frame(frame, bundle, metadata, signal_date,
                                         calendar=calendar, signal_kind=kind)
    return archive_signals(generated, path, calendar=calendar)


def associate_results(prices, archive_path=None, *, signal_ids=None, calendar=None):
    """Store observed target OHLC after its close, without updating the signal table."""
    prices = normalize_prices(prices).set_index(["date", "ticker"])
    signals = read_signals(archive_path)
    if signals.empty:
        return read_signals(archive_path, with_results=True)
    if signal_ids is not None:
        if not set(signal_ids).issubset(set(signals.signal_id)):
            raise ValueError("Identifiant de signal absent de l'archive.")
        signals = signals[signals.signal_id.isin(signal_ids)]
    now = inference._utc_now()
    contexts = {}
    with closing(_connect(archive_path)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        for row in signals.to_dict("records"):
            day = row["date"]
            if day not in contexts:
                contexts[day] = session_pair(day, calendar)
            expected = contexts[day]
            if expected["target_date"] != row["target_date"] or expected["target_close_at_utc"] != row["target_close_at_utc"]:
                raise ValueError("Calendrier de résultat incompatible avec le signal archivé.")
            key = (row["target_date"], row["ticker"])
            if now < expected["target_close_at_utc"] or key not in prices.index:
                continue
            quote = prices.loc[key]
            amplitude = float(100 * (quote.high - quote.low) / quote.close)
            result = {"observed_high": float(quote.high), "observed_low": float(quote.low),
                      "observed_close": float(quote.close), "observed_amplitude": amplitude,
                      "observed_class": int(amplitude >= row["amplitude_threshold_q"])}
            stored = db.execute("SELECT payload FROM outcomes WHERE signal_id = ?", (row["signal_id"],)).fetchone()
            if stored:
                old = json.loads(stored[0])
                if _json({k: old[k] for k in result}) != _json(result):
                    raise ValueError("Conflit: résultat déjà archivé avec des cours différents.")
                continue
            db.execute("INSERT INTO outcomes VALUES (?, ?)",
                       (row["signal_id"], _json({**result, "observed_at_utc": now})))
    combined = read_signals(archive_path, with_results=True)
    return combined if signal_ids is None else combined[combined.signal_id.isin(signal_ids)].reset_index(drop=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Émettre et archiver un signal Risk AI, sans entraînement.")
    parser.add_argument("--signal-date", required=True)
    parser.add_argument("--kind", required=True, choices=["prospective", "historical_replay"])
    parser.add_argument("--tickers", nargs="+")
    parser.add_argument("--prices", type=Path, default=PRICES_PATH)
    parser.add_argument("--market", type=Path, default=MARKET_PATH)
    parser.add_argument("--calendar", type=Path, help="CSV explicite date/open/close (UTC avec fuseau). Sinon XNYS.")
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE_PATH)
    parser.add_argument("--export", type=Path)
    parser.add_argument("--with-results", action="store_true")
    args = parser.parse_args(argv)
    from .data_loader import load_sources
    from .features import build_features
    prices, market = load_sources(args.prices, args.market)
    features = build_features(prices, market)
    rows = features[features.date.eq(pd.Timestamp(args.signal_date))].dropna(subset=FEATURES)
    if args.tickers:
        if not set(args.tickers).issubset(set(rows.ticker)):
            parser.error("Un ticker demandé est absent ou son historique est incomplet.")
        rows = rows[rows.ticker.isin(args.tickers)]
    calendar = pd.read_csv(args.calendar) if args.calendar else None
    bundle, metadata = inference.load_bundle()
    issued = issue_signals(rows, bundle, metadata, args.signal_date, archive_path=args.archive,
                           calendar=calendar, signal_kind=args.kind)
    result = (associate_results(prices, args.archive, signal_ids=issued.signal_id.tolist(), calendar=calendar)
              if args.with_results else issued)
    if args.export:
        args.export.parent.mkdir(parents=True, exist_ok=True)
        result.to_csv(args.export, index=False)
    print(result.to_json(orient="records", date_format="iso", force_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
