import math
import pandas as pd
from .inference import observed_class_for_date


def replay_archived_predictions(predictions: pd.DataFrame, dataset: pd.DataFrame, signal_date, q=None):
    """Evaluate archived out-of-sample predictions only after the target OHLC is present."""
    d = pd.Timestamp(signal_date)
    archived = predictions[pd.to_datetime(predictions.date).eq(d)].copy()
    if archived.empty:
        raise ValueError("Aucun signal hors échantillon archivé pour cette date.")
    if q is None and archived.q.nunique(dropna=False) != 1:
        raise ValueError("Sélectionnez un seul seuil d'amplitude pour le rejeu.")
    threshold = float(q if q is not None else archived.q.iloc[0])
    if not math.isfinite(threshold):
        raise ValueError("Le seuil d'amplitude du rapport doit être fini.")
    candidates = dataset[dataset.ticker.isin(archived.ticker)]
    observed = observed_class_for_date(candidates, d, threshold)
    keys = ["ticker", "target_date"]
    archived["target_date"] = pd.to_datetime(archived.target_date)
    replay = archived.drop(columns="amplitude_next", errors="ignore").merge(
        observed[[*keys, "amplitude_next", "observed_class"]],
        on=keys, how="left", validate="one_to_one",
    )
    if replay.observed_class.isna().any():
        raise ValueError("Évaluation refusée : cible absente ou date cible différente du rapport.")
    return replay

