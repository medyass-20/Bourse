"""Freeze/verify a corrected experiment snapshot. This module never fits a model."""
import argparse
import hashlib
import importlib.metadata as metadata
import json
import platform
from pathlib import Path

import pandas as pd

from .__main__ import prepare_dataset
from .config import DATASET_PATH, FEATURES, FOLDS, MARKET_PATH, PRICES_PATH, PROJECT_DIR
from .data_loader import load_sources
from .labels import threshold_from_train
from .validation import get_final_test_masks, get_walk_forward_splits

DEFAULT_PREPARATION = PROJECT_DIR / "experiments" / "step5_preparation"
TRAINING_PACKAGES = ["numpy", "pandas", "pyarrow", "scikit-learn", "scipy", "joblib",
                     "threadpoolctl", "python-dateutil", "pytz", "tzdata", "narwhals", "six"]


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def environment():
    return {"python": platform.python_version(), "packages": {p: metadata.version(p) for p in TRAINING_PACKAGES}}


def counts(prices, market, dataset):
    return {"prices": len(prices), "market_sessions": len(market), "tickers": int(prices.ticker.nunique()),
            "feature_rows": len(dataset), "labeled_rows": int(dataset.amplitude_next.notna().sum()),
            "inference_rows": int(dataset.amplitude_next.isna().sum()),
            "source_start": str(prices.date.min().date()), "source_end": str(prices.date.max().date())}


def verify_preparation(folder=DEFAULT_PREPARATION):
    """Read-only preflight. Refuse changed inputs/code/environment before any fit."""
    folder = Path(folder)
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    for relative, digest in manifest["files_sha256"].items():
        if sha256(folder / relative) != digest:
            raise ValueError(f"Snapshot/verrou modifié: {relative}")
    for relative, digest in manifest["code_sha256"].items():
        if sha256(PROJECT_DIR / relative) != digest:
            raise ValueError(f"Code modifié depuis la préparation: {relative}")
    if environment() != manifest["environment"]:
        raise ValueError("Environnement différent du verrou: utiliser le Python et les versions enregistrés, ou préparer une nouvelle expérience.")
    return manifest


def prepare_experiment(folder=DEFAULT_PREPARATION, cutoff="2026-11-13"):
    folder = Path(folder)
    if folder.exists():
        manifest = verify_preparation(folder)
        if manifest["cutoff"] != cutoff:
            raise ValueError("Ce dossier contient déjà un autre snapshot. Choisir un nouveau dossier.")
        return manifest
    prices, market = load_sources(PRICES_PATH, MARKET_PATH)
    source_sha = {"prices": sha256(PRICES_PATH), "market": sha256(MARKET_PATH)}
    corrected_current, _ = prepare_dataset(prices, market)
    current_counts = counts(prices, market, corrected_current)
    prices = prices.loc[prices.date.le(cutoff)].copy()
    market = market.loc[market.date.le(cutoff)].copy()
    dataset, exclusions = prepare_dataset(prices, market)
    labeled = dataset.dropna(subset=["amplitude_next", "target_date"])
    folds = []
    for name, train, valid in get_walk_forward_splits(labeled):
        if not train.any() or not valid.any():
            raise ValueError(f"Pli vide: {name}")
        folds.append({"fold": name, "n_train": int(train.sum()), "n_validation": int(valid.sum()),
                      "q_train": threshold_from_train(labeled.loc[train])})
    train, test = get_final_test_masks(labeled)
    if not train.any() or not test.any():
        raise ValueError("Train/test final vide.")
    # A new folder only. Existing sources, datasets, models and checkpoints are untouched.
    folder.mkdir(parents=True, exist_ok=False)
    prices.to_parquet(folder / "prices.parquet", index=False)
    market.to_parquet(folder / "market.parquet", index=False)
    dataset.to_parquet(folder / "risk_dataset.parquet", index=False)
    exclusions.to_csv(folder / "exclusions.csv", index=False)
    pd.DataFrame(folds).to_csv(folder / "folds.csv", index=False)
    env = environment()
    (folder / "requirements-training.lock.txt").write_text(
        f"# Python {env['python']}; observed local training dependencies\n" +
        "".join(f"{p}=={v}\n" for p, v in env["packages"].items()), encoding="utf-8")
    code_sha = {p.relative_to(PROJECT_DIR).as_posix(): sha256(p)
                for p in sorted((PROJECT_DIR / "risk_ai").glob("*.py"))}
    files_sha = {p.name: sha256(p) for p in sorted(folder.iterdir()) if p.is_file()}
    identity = {"files": files_sha, "code": code_sha, "environment": env, "features": FEATURES, "folds": FOLDS}
    fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    manifest = {"cutoff": cutoff, "snapshot_kind": "Corrected reconstruction from current sources; original immutable CDC snapshot unavailable",
        "training_performed": False, "selection_metric": "f1_macro",
        "fold_aggregation": "sum(n_validation * f1_macro) / sum(n_validation)",
        "tie_break": "ascending model name", "features": FEATURES, "folds": folds,
        "counts": counts(prices, market, dataset), "corrected_current_source_counts": current_counts,
        "persisted_legacy_dataset": {"sha256": sha256(DATASET_PATH), "rows": len(pd.read_parquet(DATASET_PATH))},
        "source_files_sha256": source_sha, "files_sha256": files_sha, "code_sha256": code_sha,
        "environment": env, "experiment_fingerprint": fingerprint,
        "run_directory": f"runs/{fingerprint}",
        "final_evaluation": {"n_train": int(train.sum()), "n_test": int(test.sum()),
                             "q_train": threshold_from_train(labeled.loc[train])},
        "exclusions": exclusions[exclusions.stage.eq("features")].reason.value_counts().to_dict(),
        "unavailable_targets": exclusions[exclusions.stage.eq("target")].reason.value_counts().to_dict(),
        "limitations": ["CDC specifies macro F1 but does not specify fold weighting; current code weights by validation rows",
                       "Matching CDC counts does not establish identity of adjusted historical prices with the original pilot",
                       "Colab dependency installation and Python compatibility not verified locally",
                       "Historical test already consulted: exploratory comparison, not independent prospective confirmation",
                       "Old checkpoints lack code/environment signatures; use only the new fingerprint-scoped run directory"]}
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return verify_preparation(folder)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Préparation/vérification étape 5, sans entraînement.")
    parser.add_argument("--prepare", action="store_true", help="Créer un snapshot séparé; sinon vérifier seulement.")
    parser.add_argument("--folder", type=Path, default=DEFAULT_PREPARATION)
    args = parser.parse_args(argv)
    manifest = prepare_experiment(args.folder) if args.prepare else verify_preparation(args.folder)
    print(json.dumps({k: manifest[k] for k in ["cutoff", "counts", "folds", "final_evaluation", "experiment_fingerprint", "training_performed"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
