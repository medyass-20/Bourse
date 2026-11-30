import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from .config import FEATURES, MODELS_DIR


def load_bundle(model_path=None, metadata_path=None):
    model_path = Path(model_path or MODELS_DIR / "latest.joblib")
    metadata_path = Path(metadata_path or model_path.with_suffix(".json"))
    bundle = joblib.load(model_path)
    meta = json.loads(metadata_path.read_text(encoding="utf-8"))
    if bundle.get("features") != FEATURES or meta.get("features") != FEATURES:
        raise ValueError("Le modèle ne correspond pas aux 22 features QuantPilot Risk AI V2.0.")
    return bundle, meta


def predict_frame(frame: pd.DataFrame, bundle, metadata, signal_date=None):
    missing = sorted(set(FEATURES) - set(frame.columns))
    if missing:
        raise ValueError(f"Features absentes: {missing}")
    if signal_date is not None:
        signal_date = pd.Timestamp(signal_date)
        cutoff = metadata.get("last_target_date", metadata.get("training_end"))
        last_target_used = pd.Timestamp(cutoff)
        if pd.isna(last_target_used) or pd.isna(signal_date):
            raise ValueError("Une date de signal et une date de fin d'entraînement valides sont requises.")
        if last_target_used > signal_date:
            raise ValueError("Refus: le modèle a été entraîné après la date du signal historique.")
    x = frame[FEATURES]
    name, model, q = bundle["model_name"], bundle["model"], bundle["q"]
    if name == "majority":
        score = np.full(len(frame), model["class"], dtype=float)
    elif name == "persistence":
        score = (frame.DailyRange.to_numpy() * 100 >= q).astype(float)
    else:
        score = model.predict_proba(x)[:, 1]
    return pd.DataFrame({"date": frame.date, "ticker": frame.ticker,
        "predicted_class": (score >= bundle["decision_threshold"]).astype(int),
        "high_amplitude_score": score, "amplitude_threshold_q": q})


def observed_class_for_date(dataset, signal_date, q):
    """Require actual target OHLC values before returning any realized class."""
    rows = dataset[pd.to_datetime(dataset.date).eq(pd.Timestamp(signal_date))].copy()
    values = rows[["high_next", "low_next", "close_next", "amplitude_next"]]
    if rows.empty or values.isna().any(axis=None) or rows.close_next.le(0).any():
        raise ValueError("Évaluation refusée: High, Low et Close de la séance cible ne sont pas tous disponibles.")
    rows["observed_class"] = (rows.amplitude_next >= q).astype(int)
    return rows

