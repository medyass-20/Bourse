import hashlib
import json
import platform
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import (AMPLITUDE_QUANTILE, DECISION_THRESHOLD, FEATURES, MODELS_DIR,
                     REPORTS_DIR, TEST_END_EXCLUSIVE, TEST_START)
from .labels import labels_at_threshold, threshold_from_train
from .metrics import accuracy_by_session, classification_metrics
from .validation import get_final_test_masks, get_walk_forward_splits


def model_names(include_challengers=False):
    names = ["majority", "persistence", "logistic_regression", "hist_gradient_boosting"]
    if include_challengers:
        names += ["random_forest", "lightgbm"]
    return names


def make_model(name):
    if name == "logistic_regression":
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                             LogisticRegression(max_iter=1000, class_weight=None, random_state=42))
    if name == "hist_gradient_boosting":
        return make_pipeline(SimpleImputer(strategy="median"), HistGradientBoostingClassifier(
            max_iter=120, max_leaf_nodes=15, min_samples_leaf=80,
            learning_rate=0.08, l2_regularization=2, early_stopping=False, random_state=42))
    if name == "random_forest":
        return make_pipeline(SimpleImputer(strategy="median"), RandomForestClassifier(
            n_estimators=160, min_samples_leaf=5, n_jobs=-1, random_state=42, class_weight="balanced"))
    if name == "lightgbm":
        try:
            from lightgbm import LGBMClassifier
        except ImportError as exc:
            raise ImportError("Installer lightgbm dans Colab pour activer ce challenger.") from exc
        return make_pipeline(SimpleImputer(strategy="median"), LGBMClassifier(
            n_estimators=160, learning_rate=0.05, num_leaves=15, verbosity=-1, n_jobs=-1, random_state=42))
    raise ValueError(f"Modèle inconnu: {name}")


def _digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _scores(model, name, test, q):
    if name == "majority":
        cls = int((test.get("_majority_class", pd.Series([0])).iloc[0]))
        return np.full(len(test), cls, dtype=int), np.full(len(test), float(cls))
    if name == "persistence":
        score = (test.DailyRange * 100 >= q).astype(float).to_numpy()
        return score.astype(int), score
    scores = model.predict_proba(test[FEATURES])[:, 1]
    return (scores >= DECISION_THRESHOLD).astype(int), scores


def _fit_predict(name, train, valid, q):
    y_train = labels_at_threshold(train, q).to_numpy()
    model = None
    if name == "majority":
        pred = np.full(len(valid), int(np.bincount(y_train, minlength=2).argmax()), dtype=int)
        return model, pred, pred.astype(float)
    if name == "persistence":
        scores = (valid.DailyRange * 100 >= q).astype(float).to_numpy()
        return model, scores.astype(int), scores
    model = make_model(name)
    model.fit(train[FEATURES], y_train)
    scores = model.predict_proba(valid[FEATURES])[:, 1]
    return model, (scores >= DECISION_THRESHOLD).astype(int), scores


def _checkpoint_path(checkpoint_dir, fold, name):
    return Path(checkpoint_dir) / f"{fold}__{name}.joblib" if checkpoint_dir else None


def run_walk_forward(dataset, prices_sha256="", market_sha256="", checkpoint_dir=None,
                     include_challengers=False):
    """Execute only when called by the Colab notebook; checkpoints are fold/model scoped."""
    labeled = dataset.dropna(subset=["amplitude_next", "target_date"]).copy()
    names = model_names(include_challengers)
    metric_rows, pred_frames = [], []
    for fold, train_mask, val_mask in get_walk_forward_splits(labeled):
        train, valid = labeled.loc[train_mask].copy(), labeled.loc[val_mask].copy()
        if train.empty or valid.empty:
            raise ValueError(f"Pli vide: {fold} (train={len(train)}, validation={len(valid)}).")
        q = threshold_from_train(train)
        y = labels_at_threshold(valid, q).to_numpy()
        for name in names:
            cp = _checkpoint_path(checkpoint_dir, fold, name)
            payload = None
            checkpoint_signature = f"{prices_sha256}:{market_sha256}:{len(dataset)}:{name}:{fold}"
            if cp and cp.exists():
                try:
                    cached = joblib.load(cp)
                    if (cached.get("signature") == checkpoint_signature and cached.get("q") == q
                        and cached.get("n_train") == len(train) and cached.get("n_valid") == len(valid)):
                        payload = cached
                except Exception:
                    payload = None
            if payload is None:
                fitted, yp, score = _fit_predict(name, train, valid, q)
                payload = {"model": fitted, "y_pred": yp, "scores": score, "q": q,
                           "n_train": len(train), "n_valid": len(valid), "signature": checkpoint_signature}
                if cp:
                    cp.parent.mkdir(parents=True, exist_ok=True)
                    joblib.dump(payload, cp)
            metrics = classification_metrics(y, payload["y_pred"], payload["scores"], valid.date,
                                            total_coverage=len(valid), tickers=valid.ticker,
                                            universe_size=dataset.ticker.nunique())
            metric_rows.append({"model": name, "fold": fold, "q": q, "n_train": len(train), **metrics})
            pred_frames.append(pd.DataFrame({"model": name, "fold": fold, "date": valid.date.to_numpy(),
                "target_date": valid.target_date.to_numpy(), "ticker": valid.ticker.to_numpy(),
                "q": q, "amplitude_next": valid.amplitude_next.to_numpy(), "y_true": y,
                "y_pred": payload["y_pred"], "score_high_amplitude": payload["scores"]}))
    metrics = pd.DataFrame(metric_rows)
    predictions = pd.concat(pred_frames, ignore_index=True) if pred_frames else pd.DataFrame()
    return metrics, predictions


def select_model(metrics):
    summary = pd.DataFrame([{"model": name,
        "f1_macro_weighted": np.average(group.f1_macro, weights=group.n), "folds": len(group)}
        for name, group in metrics.groupby("model")])
    summary = summary.sort_values(["f1_macro_weighted", "model"], ascending=[False, True]).reset_index(drop=True)
    return str(summary.iloc[0].model), summary


def fit_final_models(dataset, selected_name, prices_path, market_path, output_dir=None):
    """Train evaluation-only pre-test and latest production bundles. Call from Colab."""
    output_dir = Path(output_dir or MODELS_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)
    labeled = dataset.dropna(subset=["amplitude_next", "target_date"]).copy()
    pretest_mask, test_mask = get_final_test_masks(labeled)
    pretest, test = labeled.loc[pretest_mask].copy(), labeled.loc[test_mask].copy()
    if pretest.empty or test.empty:
        raise ValueError("Ensemble train/test final vide: vérifier les dates présentes dans les sources.")
    q_eval = threshold_from_train(pretest)
    eval_bundle = _fit_bundle(selected_name, pretest, q_eval)
    test_y = labels_at_threshold(test, q_eval).to_numpy()
    test_pred, test_scores = _predict_bundle(eval_bundle, test)
    test_metrics = classification_metrics(test_y, test_pred, test_scores, test.date, len(test),
                                          tickers=test.ticker, universe_size=dataset.ticker.nunique())
    test_predictions = pd.DataFrame({"date": test.date, "target_date": test.target_date, "ticker": test.ticker,
        "amplitude_next": test.amplitude_next, "q": q_eval, "y_true": test_y,
        "y_pred": test_pred, "score_high_amplitude": test_scores})
    _save_bundle(output_dir, "evaluation", eval_bundle, pretest, prices_path, market_path)

    production = labeled.copy()
    q_latest = threshold_from_train(production)
    latest_bundle = _fit_bundle(selected_name, production, q_latest)
    _save_bundle(output_dir, "latest", latest_bundle, production, prices_path, market_path)
    return test_metrics, test_predictions, eval_bundle, latest_bundle


def _fit_bundle(name, data, q):
    model = make_model(name) if name not in ("majority", "persistence") else None
    y = labels_at_threshold(data, q).to_numpy()
    if name == "majority":
        model = {"class": int(np.bincount(y, minlength=2).argmax())}
    elif name == "persistence":
        model = {"class": "persistence"}
    else:
        model.fit(data[FEATURES], y)
    return {"model_name": name, "model": model, "features": FEATURES.copy(),
            "q": float(q), "decision_threshold": DECISION_THRESHOLD,
            "horizon": "next_market_session", "version": "2.0.0"}


def _predict_bundle(bundle, frame):
    name, model, q = bundle["model_name"], bundle["model"], bundle["q"]
    if name == "majority":
        scores = np.full(len(frame), model["class"], dtype=float)
    elif name == "persistence":
        scores = (frame.DailyRange.to_numpy() * 100 >= q).astype(float)
    else:
        scores = model.predict_proba(frame[FEATURES])[:, 1]
    return (scores >= DECISION_THRESHOLD).astype(int), scores


def _save_bundle(output_dir, stem, bundle, data, prices_path, market_path):
    path = output_dir / f"{stem}.joblib"
    joblib.dump(bundle, path)
    meta = {"model_name": bundle["model_name"], "hyperparameters": _hyperparameters(bundle),
        "features": bundle["features"], "training_start": str(pd.to_datetime(data.date).min().date()),
        "training_end": str(pd.to_datetime(data.date).max().date()),
        "last_target_date": str(pd.to_datetime(data.target_date).max().date()),
        "amplitude_threshold_q": bundle["q"], "decision_threshold": DECISION_THRESHOLD,
        "horizon": bundle["horizon"], "model_version": bundle["version"],
        "libraries": {"python": platform.python_version(), "pandas": pd.__version__, "numpy": np.__version__, "scikit_learn": sklearn.__version__},
        "data_sha256": {"prices": _digest(prices_path), "market": _digest(market_path)},
        "model_sha256": _digest(path)}
    (output_dir / f"{stem}.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")


def _hyperparameters(bundle):
    if isinstance(bundle["model"], dict):
        return bundle["model"]
    estimator = bundle["model"].steps[-1][1]
    raw = estimator.get_params(deep=False)
    clean = {}
    for key, value in raw.items():
        if isinstance(value, np.generic):
            value = value.item()
        if value is None or isinstance(value, (str, int, float, bool)):
            clean[key] = value
        else:
            clean[key] = str(value)
    return {"preprocessing_steps": [name for name, _ in bundle["model"].steps[:-1]],
            "classifier": estimator.__class__.__name__, "classifier_parameters": clean}

