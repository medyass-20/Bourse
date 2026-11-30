"""Reproductible CPU experiment: python -m src.compare_lgbm24."""
from __future__ import annotations

import hashlib
import itertools
import json
from importlib.metadata import version
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

from src.features import build_labels, feature_columns
from src.quantpilot import classify, daily, fit, keys, next_sessions, ranking


ROOT = Path(__file__).resolve().parents[1]
PANEL = ROOT / "data/processed/dataset_full.parquet"
PRICES = ROOT / "data/processed/prices.parquet"
MARKET = ROOT / "data/processed/market.parquet"
REPORT = ROOT / "reports/lightgbm24_top30_v1"
MODEL = ROOT / "models/quantpilot_lgbm24_candidate_v1"
FEATURES = feature_columns("full")
GRID = list(itertools.product((7, 15), (100, 300), (1, 10)))


def fitted_lgbm(training: pd.DataFrame, settings: tuple[int, int, int]):
    dates = pd.DatetimeIndex(sorted(training.date.unique()))
    if len(dates) <= 63:
        raise ValueError("Historique trop court pour la validation interne")
    split = dates[-63]  # Dernières 63 séances, environ trois mois.
    inner = training[training.target_date < split]
    holdout = training[training.date >= split]
    if inner.empty or holdout.empty:
        raise ValueError("Validation interne vide")
    params = dict(objective="binary", num_leaves=settings[0],
                  min_child_samples=settings[1], reg_lambda=settings[2],
                  learning_rate=0.03, random_state=42, n_jobs=2, verbosity=-1)
    selection = lgb.LGBMClassifier(**params, n_estimators=1000)
    selection.fit(inner[FEATURES], inner.label,
                  eval_set=[(holdout[FEATURES], holdout.label)],
                  eval_metric="binary_logloss",
                  callbacks=[lgb.early_stopping(50, verbose=False)])
    trees = int(selection.best_iteration_)
    final = lgb.LGBMClassifier(**params, n_estimators=trees)
    final.fit(training[FEATURES], training.label)
    return final, trees, split, params


def bootstrap_difference(pair: pd.DataFrame):
    rng = np.random.default_rng(42)
    replicas = []
    for _, fold in pair.groupby("fold"):
        delta = 100 * (fold.lightgbm - fold.logistique).to_numpy()
        length = len(delta)
        if length < 10:
            raise ValueError("Pli trop court pour les blocs de dix séances")
        starts = rng.integers(0, length - 9, size=(10000, (length + 9) // 10))
        sampled = delta[starts[:, :, None] + np.arange(10)].reshape(10000, -1)
        replicas.append(sampled[:, :length].mean(axis=1))
    draws = np.mean(replicas, axis=0)
    return np.quantile(draws, [.025, .975]).tolist()


def main():
    if REPORT.exists() or MODEL.exists():
        raise FileExistsError("Expérience déjà présente : choisir un nouvel identifiant sans écraser les résultats")
    dataset = keys(pd.read_parquet(PANEL))
    if list(dataset.columns) != ["date", "ticker", *FEATURES, "excess_ret", "label"]:
        raise ValueError("Schéma full inattendu")
    if dataset[FEATURES].isna().any().any() or not np.isfinite(dataset[FEATURES].to_numpy()).all():
        raise ValueError("Indicateurs incomplets")
    prices = pd.read_parquet(PRICES)
    market = pd.read_parquet(MARKET)
    expected = build_labels(prices, market.date)
    joined = dataset[["date", "ticker", "label", "excess_ret"]].merge(
        expected, on=["date", "ticker"], suffixes=("", "_ref"), validate="one_to_one")
    for field in ["label", "excess_ret"]:
        np.testing.assert_allclose(joined[field], joined[f"{field}_ref"], equal_nan=True)
    assert len(joined) == len(dataset)
    assert len(FEATURES) == 24 and not {"label", "excess_ret", "target_date"}.intersection(FEATURES)
    assert (dataset.excess_ret.isna() & dataset.label.notna()).sum() == 0
    # Le label original donne priorité au haut en cas d'égalité des deux quantiles.
    upper = expected.groupby("date").excess_ret.transform(lambda x: x.quantile(.70))
    known = expected.excess_ret.notna()
    assert np.array_equal(expected.loc[known, "label"].eq(1).to_numpy(),
                          expected.loc[known, "excess_ret"].ge(upper[known]).to_numpy())
    tied = int(expected.loc[known].groupby("date").excess_ret.apply(
        lambda x: (x >= x.quantile(.70)).sum() > .30 * len(x)).sum())
    dataset["target_date"] = dataset.date.map(next_sessions(dataset.date))
    dates = pd.DatetimeIndex(sorted(dataset.date.unique()))
    end = dates[-1] + pd.Timedelta(days=1)
    bounds = [dates[dates.searchsorted(end - pd.DateOffset(years=k))] for k in range(5, 0, -1)]
    if len(set(bounds)) != 5 or bounds[0] <= dates[0]:
        raise ValueError("Frontières de validation incorrectes")
    sessions = {}
    reference, rows, predictions = [], [], []
    for fold, (start, stop) in enumerate(zip(bounds, bounds[1:]), 1):
        training = dataset[(dataset.target_date < start) & dataset.excess_ret.notna()].copy()
        training["label"] = training.label.eq(1).astype(int)
        validation = dataset[(dataset.date >= start) & (dataset.target_date < stop)].copy()
        if training.label.nunique() != 2 or validation.empty:
            raise ValueError(f"Pli {fold} invalide")
        sessions[fold] = (training, validation)
        baseline = fit("logistique", training, FEATURES)
        predicted = ranking(baseline, validation, FEATURES)
        measures = daily(predicted)
        reference.append(measures.precision5.mean())
        predictions.append(predicted.assign(fold=fold, model="logistique", config="reference"))
        rows.append(dict(fold=fold, model="logistique", config="reference",
                         train_start=training.date.min(), train_last=training.date.max(),
                         last_target=training.target_date.max(), valid_start=validation.date.min(),
                         valid_end=validation.date.max(), days=measures.evaluated.sum(),
                         total_days=len(measures), precision5=measures.precision5.mean(),
                         baseline=measures.baseline.mean(), trees=None, inner_cutoff=None))
        print(f"Logistique pli {fold}: {reference[-1]:.6%}", flush=True)
    reference_mean = np.mean(reference)
    if not np.isclose(reference_mean, .4074, atol=.00015):
        raise ValueError(f"Référence 24 non reproduite : {reference_mean:.6%}, attendu 40,74 %")
    print(f"Référence 24 reproduite : {reference_mean:.6%}; début du réglage LightGBM", flush=True)
    for config_id, settings in enumerate(GRID, 1):
        for fold, (training, validation) in sessions.items():
            candidate, trees, cutoff, _ = fitted_lgbm(training, settings)
            predicted = ranking(candidate, validation, FEATURES)
            measures = daily(predicted)
            name = f"L{settings[0]}_C{settings[1]}_R{settings[2]}"
            predictions.append(predicted.assign(fold=fold, model="lightgbm", config=name))
            rows.append(dict(fold=fold, model="lightgbm", config=name,
                             train_start=training.date.min(), train_last=training.date.max(),
                             last_target=training.target_date.max(), valid_start=validation.date.min(),
                             valid_end=validation.date.max(), days=measures.evaluated.sum(),
                             total_days=len(measures), precision5=measures.precision5.mean(),
                             baseline=measures.baseline.mean(), trees=trees, inner_cutoff=cutoff))
            print(f"{name} pli {fold}: {measures.precision5.mean():.6%}, {trees} arbres", flush=True)
    summary = pd.DataFrame(rows)
    all_predictions = pd.concat(predictions, ignore_index=True)
    all_predictions["known_result"] = all_predictions.excess_ret.notna()
    daily_scores = []
    top_sets = {}
    for (config, fold), part in all_predictions.groupby(["config", "fold"]):
        scored = daily(part)
        scored["config"], scored["fold"] = config, fold
        daily_scores.append(scored)
        top_sets.update({(config, fold, date): frozenset(group.ticker)
                         for date, group in part[part["rank"] <= 5].groupby("date")})
    daily_table = pd.concat(daily_scores, ignore_index=True)
    # Une seule liste de journées évaluables, préservée pour les neuf modèles.
    pivot = daily_table.pivot(index=["fold", "date"], columns="config", values="precision5")
    common = pivot.dropna()
    assert len(common) == daily_table[daily_table.config == "reference"].evaluated.sum()
    aggregate = summary.groupby(["model", "config"]).agg(
        precision5=("precision5", "mean"), baseline=("baseline", "mean"),
        evaluated_days=("days", "sum"), total_days=("total_days", "sum")).reset_index()
    aggregate["coverage"] = aggregate.evaluated_days / aggregate.total_days
    aggregate["delta_pp"] = 100 * (aggregate.precision5 - reference_mean)
    chosen = aggregate[aggregate.model == "lightgbm"].sort_values(
        ["precision5", "config"], ascending=[False, True]).iloc[0]
    name = chosen.config
    paired = common[["reference", name]].rename(columns={"reference": "logistique", name: "lightgbm"})
    difference = paired.lightgbm - paired.logistique
    wins = {"meilleurs": int((difference > 0).sum()), "egaux": int((difference == 0).sum()),
            "moins_bons": int((difference < 0).sum())}
    identical = sum(top_sets[("reference", fold, date)] == top_sets[(name, fold, date)]
                    for fold, date in paired.index)
    interval = bootstrap_difference(paired.reset_index())
    selected = GRID[[f"L{a}_C{b}_R{c}" for a, b, c in GRID].index(name)]
    final_start = bounds[-1]
    train = dataset[(dataset.target_date < final_start) & dataset.excess_ret.notna()].copy()
    train["label"] = train.label.eq(1).astype(int)
    candidate, trees, cutoff, params = fitted_lgbm(train, selected)
    reference_final = fit("logistique", train, FEATURES)
    # Séance à données complètes du dernier pli, sans colonnes de résultat futur.
    example = dataset.loc[dataset.date == bounds[-1] - pd.Timedelta(days=2), ["date", "ticker", *FEATURES]]
    if example.empty:
        example = dataset.loc[dataset.date == dataset[dataset.date < bounds[-1]].date.max(), ["date", "ticker", *FEATURES]]
    scores = candidate.predict_proba(example[FEATURES])[:, 1]
    REPORT.mkdir(parents=True)
    MODEL.mkdir(parents=True)
    joblib.dump(candidate, MODEL / "model.joblib")
    joblib.dump(reference_final, MODEL / "logistic_reference.joblib")
    reloaded = joblib.load(MODEL / "model.joblib")
    np.testing.assert_allclose(reloaded.predict_proba(example[FEATURES])[:, 1], scores, rtol=0, atol=0)
    source_hash = hashlib.sha256(PANEL.read_bytes()).hexdigest()
    metadata = dict(model="lightgbm", target="top30_vs_rest", features=FEATURES,
                    label_rule="next XNYS session: adjusted close-to-close return minus daily median; "
                               "positive when >= daily 70th percentile of known outcomes; "
                               "missing future remains unknown",
                    parameters={**params, "n_estimators": trees}, internal_cutoff=str(cutoff.date()),
                    training_start=str(train.date.min().date()), train_end=str(train.date.max().date()),
                    last_target=str(train.target_date.max().date()), n_train=len(train),
                    ticker_universe=sorted(dataset.ticker.unique().tolist()),
                    validation_reference=reference_mean, validation_candidate=float(chosen.precision5),
                    validation_gain_pp=float(chosen.delta_pp), bootstrap_95_pp=interval,
                    bootstrap="paired moving blocks of 10 trading sessions, 10,000 draws per fold, seed 42; "
                              "average of four fold means; exploratory after choosing best of eight",
                    final_test="not evaluated: 2025-11-14 to 2026-11-13 already inspected in previous experiments",
                    dataset_sha256=source_hash,
                    sha256=hashlib.sha256((MODEL / "model.joblib").read_bytes()).hexdigest(),
                    versions={k: version(k) for k in ["lightgbm", "scikit-learn", "pandas", "numpy", "pyarrow", "joblib", "exchange-calendars"]})
    (MODEL / "metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf8")
    output = classify(MODEL, example)
    expected_scores = pd.Series(scores, index=example.ticker).reindex(output.ticker).to_numpy()
    np.testing.assert_allclose(output.score, expected_scores, rtol=0, atol=0)
    assert len(output) == len(example) and output.target_date.notna().all()
    summary.to_csv(REPORT / "folds.csv", index=False)
    aggregate.to_csv(REPORT / "summary.csv", index=False)
    all_predictions.to_parquet(REPORT / "validation_predictions.parquet", index=False)
    daily_table.to_csv(REPORT / "daily.csv", index=False)
    paired.reset_index().to_csv(REPORT / "paired_best.csv", index=False)
    report = dict(reference_reproduced=True, reference_mean=reference_mean,
                  best_config=name, gain_pp=float(chosen.delta_pp), wins=wins,
                  same_top5_days=identical, same_top5_share=identical / len(paired),
                  interval_95_pp=interval, upper_tie_days=tied, unknown_future=int(dataset.excess_ret.isna().sum()),
                  evaluated_days=len(paired), test_status=metadata["final_test"])
    (REPORT / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf8")
    print(aggregate.sort_values("precision5", ascending=False).to_string(index=False), flush=True)
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
