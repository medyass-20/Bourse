import json
from pathlib import Path
import pandas as pd
from .config import (DATASET_DIR, DATASET_PATH, INFO_PATH, MARKET_PATH, PRICES_PATH,
                     PROJECT_DIR, REPORTS_DIR)
from .data_loader import load_sources
from .features import build_features, validate_ohlcv
from .labels import attach_next_session_target


def build_dataset(prices_path=PRICES_PATH, market_path=MARKET_PATH,
                  dataset_path=DATASET_PATH, info_path=INFO_PATH):
    prices, market = load_sources(prices_path, market_path)
    validate_ohlcv(prices)
    features = build_features(prices, market)
    feature_valid = features.dropna(subset=features.columns.difference(["date", "ticker"])).copy()
    dataset = attach_next_session_target(feature_valid, prices, market)
    dataset_path, info_path = Path(dataset_path), Path(info_path)
    dataset_path.parent.mkdir(parents=True, exist_ok=True)
    info_path.parent.mkdir(parents=True, exist_ok=True)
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
            "reference_delta_explanation": "Les dimensions des sources sont identiques au snapshot. Le constructeur actuel retient chaque ligne dont les 22 features sont finies après une fenêtre RV60 de 60 rendements observés; il obtient 60 lignes de plus que le compte de features de référence. L’audit antérieur ne fournit pas le masque ligne par ligne permettant d’attribuer ces 60 lignes à une exclusion précise. Les cibles complètes restent décalées du même nombre, car les 101 lignes sans séance cible disponible sont conservées pour l’inférence.",
            "strict_float_ohlc_comparison_violations": int(strict_float_violations.sum()),
            "max_ohlc_float_violation": float(strict_float_gaps.max()),
            "ohlc_validation_tolerance": "1e-12 * max(abs(OHLC), 1), pour tolérer l’arrondi IEEE aux bornes égales",
            "features": list(features.columns[2:]),
            "target": "100 * (high_next - low_next) / close_next; next date from market.parquet calendar",
            "label": "Fold-specific threshold: training amplitude_next quantile 2/3; no global label stored",
            "training_performed": False}
    info_path.write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    audit_path = REPORTS_DIR / "data_audit.json"
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    audit_path.write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    return info


if __name__ == "__main__":
    result = build_dataset()
    print(json.dumps(result, indent=2, ensure_ascii=False))
