"""Pure comparison of archived forecasts and outcomes; no model or storage writes."""
import pandas as pd

from .presentation import RISK_LABELS, SIGNAL_KINDS


def source_date_coverage(paths):
    """Inspect local date columns only; no ingestion or derived dataset construction."""
    records = []
    for path in dict.fromkeys(paths):
        if path.is_file():
            dates = pd.read_parquet(path, columns=["date"]).date
            if len(dates):
                records.append({"source": str(path), "start": dates.min(), "end": dates.max()})
    return pd.DataFrame(records, columns=["source", "start", "end"])


def comparison_rows(signals):
    """Compare only outcomes recorded against their original signal_id, never fresh prices."""
    out = signals.copy()
    for column in ["observed_amplitude", "observed_class"]:
        if column not in out:
            out[column] = float("nan")
    available = (out.result_status.eq("observed") & out.observed_class.isin([0, 1])
                 & out.observed_amplitude.notna())
    out["comparison_status"] = "En attente"
    out.loc[available, "comparison_status"] = "Incorrecte"
    out.loc[available & out.predicted_class.eq(out.observed_class), "comparison_status"] = "Correcte"
    out["predicted_label"] = out.predicted_class.map(RISK_LABELS)
    out["observed_label"] = out.observed_class.where(available).map(RISK_LABELS)
    out["observed_amplitude"] = out.observed_amplitude.where(available)
    out["high_amplitude_score_pct"] = out.high_amplitude_score.mul(100)
    out["signal_status"] = out.signal_kind.map(SIGNAL_KINDS)
    return out.sort_values(["target_date", "ticker", "signal_id"], ascending=[False, True, True])


def merge_comparison_archives(frames):
    """Keep one row per immutable signal, preferring the copy with an observed result."""
    rows = comparison_rows(pd.concat(frames, ignore_index=True))
    return (rows.sort_values("comparison_status", key=lambda status: status.eq("En attente"), kind="stable")
            .drop_duplicates("signal_id")
            .sort_values(["target_date", "ticker", "signal_id"], ascending=[False, True, True]))


def filter_comparisons(rows, target_dates=(), tickers=(), kinds=(), models=()):
    mask = pd.Series(True, index=rows.index)
    for column, selected in [("target_date", target_dates), ("ticker", tickers),
                             ("signal_kind", kinds), ("model_sha256", models)]:
        if len(selected):
            mask &= rows[column].isin(selected)
    return rows.loc[mask].copy()


def comparison_summary(rows):
    correct = int(rows.comparison_status.eq("Correcte").sum())
    incorrect = int(rows.comparison_status.eq("Incorrecte").sum())
    evaluated = correct + incorrect
    return {"sessions": int(rows.target_date.nunique()), "signals": len(rows),
            "correct": correct, "incorrect": incorrect, "pending": len(rows) - evaluated,
            "evaluated": evaluated, "accuracy": correct / evaluated if evaluated else None}


def comparison_confusion(rows):
    """Fixed 2x2 ordering: observed classes in rows, predictions in columns."""
    evaluated = rows.loc[rows.comparison_status.isin(["Correcte", "Incorrecte"])]
    return pd.DataFrame([[int((evaluated.observed_class.eq(actual) &
                              evaluated.predicted_class.eq(predicted)).sum())
                          for predicted in (0, 1)] for actual in (0, 1)],
                        index=["Réelle normale", "Réelle élevée"],
                        columns=["Prédite normale", "Prédite élevée"])
