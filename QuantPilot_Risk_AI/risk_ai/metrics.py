import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, precision_recall_fscore_support, roc_auc_score)


def classification_metrics(y_true, y_pred, scores, dates=None, total_coverage=None,
                           tickers=None, universe_size=None):
    y_true, y_pred, scores = np.asarray(y_true), np.asarray(y_pred), np.asarray(scores)
    pr, rc, _, _ = precision_recall_fscore_support(y_true, y_pred, labels=[0, 1], zero_division=0)
    try:
        auc = float(roc_auc_score(y_true, scores)) if len(np.unique(y_true)) == 2 else float("nan")
    except ValueError:
        auc = float("nan")
    result = {
        "n": int(len(y_true)), "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "precision_class_0": float(pr[0]), "precision_class_1": float(pr[1]),
        "recall_class_0": float(rc[0]), "recall_class_1": float(rc[1]),
        "roc_auc": auc, "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
        "n_actions_covered": int(pd.Series(tickers).nunique()) if tickers is not None else None,
        "coverage": (float(pd.Series(tickers).nunique() / universe_size)
                     if tickers is not None and universe_size else float("nan")),
    }
    if dates is not None:
        daily = pd.DataFrame({"date": pd.to_datetime(dates), "correct": y_true == y_pred}).groupby("date").correct.mean()
        result["daily_accuracy_mean"] = float(daily.mean()) if len(daily) else float("nan")
    return result


def accuracy_by_session(predictions: pd.DataFrame) -> pd.DataFrame:
    return (predictions.assign(correct=predictions.y_true == predictions.y_pred)
            .groupby(["model", "fold", "date"], as_index=False).agg(accuracy=("correct", "mean"), n=("correct", "size")))

