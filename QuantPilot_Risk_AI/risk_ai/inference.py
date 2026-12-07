import hashlib
import io
import json
import re
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from .config import FEATURES, MODELS_DIR
from .session_calendar import session_date, session_pair


def _utc_now():
    return pd.Timestamp.now(tz="UTC")


def load_bundle(model_path=None, metadata_path=None):
    model_path = Path(model_path or MODELS_DIR / "latest.joblib")
    metadata_path = Path(metadata_path or model_path.with_suffix(".json"))
    meta = json.loads(metadata_path.read_text(encoding="utf-8"))
    model_bytes = model_path.read_bytes()
    digest = hashlib.sha256(model_bytes).hexdigest()
    if meta.get("model_sha256", digest) != digest:
        raise ValueError("L'empreinte SHA-256 du modèle ne correspond pas aux métadonnées.")
    bundle = joblib.load(io.BytesIO(model_bytes))
    if bundle.get("features") != FEATURES or meta.get("features") != FEATURES:
        raise ValueError("Le modèle ne correspond pas aux 22 features QuantPilot Risk AI V2.0.")
    for key, metadata_key in [("model_name", "model_name"), ("version", "model_version"),
                              ("q", "amplitude_threshold_q"), ("decision_threshold", "decision_threshold")]:
        if metadata_key in meta and bundle.get(key) != meta[metadata_key]:
            raise ValueError(f"Modèle et métadonnées incompatibles: {metadata_key}.")
    meta["model_sha256"] = digest
    return bundle, meta


def _input_context(frame, bundle, metadata, signal_date=None, calendar=None):
    missing = sorted(set(FEATURES) - set(frame.columns))
    if missing:
        raise ValueError(f"Features absentes: {missing}")
    if frame.empty or not {"date", "ticker"}.issubset(frame.columns):
        raise ValueError("Un lot non vide avec date et ticker est requis.")
    dates = frame.date.map(session_date)
    if dates.nunique() != 1:
        raise ValueError("Le lot doit contenir une seule séance de signal.")
    day = session_date(signal_date) if signal_date is not None else dates.iloc[0]
    if not dates.eq(day).all():
        raise ValueError("La date du lot diffère de la date de signal.")
    if (not frame.ticker.map(lambda v: isinstance(v, str)).all()
            or not frame.ticker.str.fullmatch(r"[A-Z][A-Z0-9]*(?:[.\-][A-Z0-9]+)*", na=False).all()
            or frame.ticker.duplicated().any()):
        raise ValueError("Tickers invalides ou dupliqués dans le lot.")
    cutoff = metadata.get("last_target_date", metadata.get("training_end"))
    if cutoff is None or session_date(cutoff) > day:
        raise ValueError("Refus: fin d'entraînement absente ou postérieure à la date du signal historique.")
    x = frame[FEATURES].astype(float)
    if not np.isfinite(x.to_numpy()).all():
        raise ValueError("Les 22 features doivent être finies.")
    q, threshold = float(bundle["q"]), float(bundle["decision_threshold"])
    version = bundle.get("version", metadata.get("model_version"))
    sha = metadata.get("model_sha256", "")
    if (not np.isfinite(q) or q <= 0 or not np.isfinite(threshold) or not 0 <= threshold <= 1
            or not version or not bundle.get("model_name") or not re.fullmatch("[0-9a-f]{64}", sha)):
        raise ValueError("Contrat incomplet: modèle, version, SHA-256 ou seuils invalides.")
    context = {"date": day, "signal_date": day, **session_pair(day, calendar),
               "amplitude_threshold_q": q, "decision_threshold": threshold,
               "model_name": bundle["model_name"], "model_version": str(version), "model_sha256": sha}
    return x, context


def _feature_hashes(x):
    return [hashlib.sha256(json.dumps(values, allow_nan=False).encode()).hexdigest()
            for values in x.to_numpy().tolist()]


def predict_frame(frame: pd.DataFrame, bundle, metadata, signal_date=None, *, calendar=None, signal_kind=None):
    x, context = _input_context(frame, bundle, metadata, signal_date, calendar)
    now = _utc_now()
    if now < context["signal_close_at_utc"]:
        raise ValueError("La séance du signal n'est pas encore terminée.")
    kind = signal_kind or ("prospective" if now < context["target_open_at_utc"] else "historical_replay")
    if kind not in ("prospective", "historical_replay"):
        raise ValueError("Type de signal attendu: prospective ou historical_replay.")
    if kind == "prospective" and now >= context["target_open_at_utc"]:
        raise ValueError("Génération prospective refusée: la séance cible est déjà ouverte.")
    name, model, q = bundle["model_name"], bundle["model"], bundle["q"]
    if name == "majority":
        score = np.full(len(frame), model["class"], dtype=float)
    elif name == "persistence":
        score = (frame.DailyRange.to_numpy() * 100 >= q).astype(float)
    else:
        score = model.predict_proba(x)[:, 1]
    if not np.isfinite(score).all() or ((score < 0) | (score > 1)).any():
        raise ValueError("Scores de classe élevée invalides.")
    now = _utc_now()
    if kind == "prospective" and now >= context["target_open_at_utc"]:
        raise ValueError("Génération prospective refusée: ouverture cible atteinte pendant le calcul.")
    return pd.DataFrame({**context, "ticker": frame.ticker,
        "predicted_class": (score >= bundle["decision_threshold"]).astype(int),
        "high_amplitude_score": score, "features_sha256": _feature_hashes(x),
        "signal_kind": kind, "generated_at_utc": now})


def observed_class_for_date(dataset, signal_date, q):
    """Require actual target OHLC values before returning any realized class."""
    rows = dataset[pd.to_datetime(dataset.date).eq(pd.Timestamp(signal_date))].copy()
    values = rows[["high_next", "low_next", "close_next", "amplitude_next"]]
    if rows.empty or values.isna().any(axis=None) or rows.close_next.le(0).any():
        raise ValueError("Évaluation refusée: High, Low et Close de la séance cible ne sont pas tous disponibles.")
    rows["observed_class"] = (rows.amplitude_next >= q).astype(int)
    return rows

