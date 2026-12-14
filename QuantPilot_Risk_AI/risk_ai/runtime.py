"""Opt-in reversible Streamlit configuration; unset the environment variable to restore defaults."""
import json
import os
from pathlib import Path

from .config import DATASET_PATH, MODELS_DIR, PRICES_PATH, REPORTS_DIR


def load_runtime():
    configured = os.environ.get("QUANTPILOT_RUNTIME_CONFIG")
    defaults = {"dataset": DATASET_PATH, "prices": PRICES_PATH, "models": MODELS_DIR,
                "reports": REPORTS_DIR, "archive": None, "daily_followup": False, "notice": ""}
    if not configured:
        return defaults
    path = Path(configured).resolve()
    spec = json.loads(path.read_text(encoding="utf-8"))
    for key in ["dataset", "prices", "models", "reports", "archive"]:
        if key in spec:
            value = Path(spec[key])
            defaults[key] = value if value.is_absolute() else (path.parent / value).resolve()
    defaults["notice"] = spec.get("notice", "Configuration de recette finale")
    defaults["daily_followup"] = spec.get("daily_followup") is True
    return defaults
