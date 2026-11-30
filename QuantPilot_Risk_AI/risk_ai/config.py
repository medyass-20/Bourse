from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
BOURSE_ROOT = PROJECT_DIR.parent
PROCESSED_DIR = BOURSE_ROOT / "data" / "processed"
PRICES_PATH = PROCESSED_DIR / "prices.parquet"
MARKET_PATH = PROCESSED_DIR / "market.parquet"
DATASET_DIR = PROJECT_DIR / "data" / "processed"
DATASET_PATH = DATASET_DIR / "risk_dataset.parquet"
INFO_PATH = DATASET_DIR / "risk_dataset_info.json"
REPORTS_DIR = PROJECT_DIR / "reports"
MODELS_DIR = PROJECT_DIR / "models"

FEATURES = [
    "RV5", "RV10", "RV20", "RV60", "RV5_RV20",
    "DailyRange", "Range5", "ATR14Normalized", "BollingerWidth20",
    "Return1", "Return5", "Return20", "MaxAbsReturn5",
    "DownsideVol20", "Drawdown20", "RelativeVolume20", "VolumeChange5", "Gap",
    "SP500Return5", "SP500Vol20", "VIX", "VIXChange5",
]

FOLDS = [
    ("fold_1", "2015-11-15", "2021-11-15", "2022-11-15"),
    ("fold_2", "2015-11-15", "2022-11-15", "2023-11-15"),
    ("fold_3", "2015-11-15", "2023-11-15", "2024-11-15"),
    ("fold_4", "2015-11-15", "2024-11-15", "2025-11-15"),
]
TEST_START = "2025-11-15"
TEST_END_EXCLUSIVE = "2026-11-14"
AMPLITUDE_QUANTILE = 2 / 3
DECISION_THRESHOLD = 0.5

