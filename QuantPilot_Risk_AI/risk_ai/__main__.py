import json
from pathlib import Path
import numpy as np
import pandas as pd
from .config import DATASET_PATH, FEATURES, INFO_PATH, MARKET_PATH, PRICES_PATH, REPORTS_DIR
from .data_loader import load_sources
from .features import build_features, feature_exclusions
from .input_validation import normalize_sources
from .labels import attach_next_session_target


def prepare_dataset(prices, market):
    """Prepare in memory; unavailable targets stay in the inference population."""
    prices, market = normalize_sources(prices, market)
    features = build_features(prices, market)
    exclusions = feature_exclusions(prices, market, features)
    feature_valid = features.loc[np.isfinite(features.iloc[:, 2:]).all(axis=1)].copy()
    dataset = attach_next_session_target(feature_valid, prices, market)
    unavailable = dataset.loc[dataset.amplitude_next.isna(), ["date", "ticker", "target_date"]].copy()
    unavailable["stage"] = "target"
    unavailable["reason"] = np.where(unavailable.target_date.isna(),
                                      "next_session_unavailable", "missing_target_session")
    unavailable["missing_features"] = ""
    # These target entries explain an unavailable label, not a discarded inference row.
    exclusions["target_date"] = pd.NaT
    exclusions = pd.concat([exclusions, unavailable], ignore_index=True)
    return dataset, exclusions.sort_values(["date", "ticker", "stage"]).reset_index(drop=True)


def build_dataset(prices_path=PRICES_PATH, market_path=MARKET_PATH,
                  dataset_path=DATASET_PATH, info_path=INFO_PATH, *,
                  audit_path=None, exclusions_path=None):
    prices, market = load_sources(prices_path, market_path)
    dataset, exclusions = prepare_dataset(prices, market)
    dataset_path, info_path = Path(dataset_path), Path(info_path)
    audit_path = Path(audit_path) if audit_path is not None else REPORTS_DIR / "data_audit.json"
    exclusions_path = Path(exclusions_path) if exclusions_path is not None else REPORTS_DIR / "dataset_exclusions.csv"
    dataset_path.parent.mkdir(parents=True, exist_ok=True)
    info_path.parent.mkdir(parents=True, exist_ok=True)
    exclusions_path.parent.mkdir(parents=True, exist_ok=True)
    exclusions.to_csv(exclusions_path, index=False)
    dataset.to_parquet(dataset_path, index=False)
    feature_count = len(dataset)
    labeled_count = int(dataset.amplitude_next.notna().sum())
    reference = {"raw_price_rows": 269409, "tickers": 100, "market_sessions": 2762,
                 "feature_rows": 263349, "labeled_rows": 263248}
    actual = {"raw_price_rows": len(prices), "tickers": int(prices.ticker.nunique()),
              "market_sessions": int(market.date.nunique()), "feature_rows": feature_count,
              "labeled_rows": labeled_count}
    strict_float_violations = ((prices.low > prices.high) | (prices.low > prices.open) |
        (prices.low > prices.close) | (prices.high < prices.open) | (prices.high < prices.close) |
        (prices.volume < 0))
    strict_float_gaps = pd.concat([
        (prices.low - prices.high).clip(lower=0), (prices.low - prices.open).clip(lower=0),
        (prices.low - prices.close).clip(lower=0), (prices.open - prices.high).clip(lower=0),
        (prices.close - prices.high).clip(lower=0)], axis=1).max(axis=1)
    info = {"project_version": "2.0.0", "source_files": [str(Path(prices_path)), str(Path(market_path))],
            "source_rows": actual["raw_price_rows"], "tickers": actual["tickers"],
            "market_sessions": actual["market_sessions"], "date_min": str(prices.date.min().date()),
            "date_max": str(prices.date.max().date()), "feature_rows": feature_count,
            "labeled_rows": labeled_count, "inference_rows": feature_count - labeled_count,
            "reference_counts": reference,
            "deltas_vs_reference": {k: actual[k] - reference[k] for k in reference},
            "reference_delta_explanation": "Comparer les dimensions et dates des sources au snapshot de référence. Les fenêtres sont calculées sur des séances consécutives du calendrier market; les exclusions observées sont détaillées dans le journal, sans imputation des séances manquantes.",
            "exclusions_file": str(exclusions_path),
            "exclusion_counts": exclusions.loc[exclusions.stage.eq("features"), "reason"].value_counts().to_dict(),
            "unavailable_target_counts": exclusions.loc[exclusions.stage.eq("target"), "reason"].value_counts().to_dict(),
            "strict_float_ohlc_comparison_violations": int(strict_float_violations.sum()),
            "max_ohlc_float_violation": float(strict_float_gaps.max()),
            "ohlc_validation_tolerance": "1e-12 * max(abs(OHLC), 1), pour tolérer l’arrondi IEEE aux bornes égales",
            "features": FEATURES.copy(),
            "target": "100 * (high_next - low_next) / close_next; next date from market.parquet calendar",
            "label": "Fold-specific threshold: training amplitude_next quantile 2/3; no global label stored",
            "training_performed": False}
    info_path.write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    audit_path.write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    return info


if __name__ == "__main__":
    result = build_dataset()
    print(json.dumps(result, indent=2, ensure_ascii=False))
