"""Replay the frozen demo with the step 5 model; never count it as prospective."""
import json
import os
from pathlib import Path
import sys

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.append(str(PROJECT / ".pytest_cache/test_dependencies"))
import pandas as pd
from risk_ai.data_loader import load_sources
from risk_ai.inference import load_bundle
from risk_ai.signals import issue_signals, associate_results

profile = json.loads((HERE / "runtime_demo.json").read_text(encoding="utf-8"))
models = Path(profile["models"])
demo = HERE / "demo"
prices, _ = load_sources(demo / "prices.parquet", demo / "market.parquet")
data = pd.read_parquet(demo / "risk_dataset.parquet")
bundle, metadata = load_bundle(models / "latest.joblib", models / "latest.json")
signal = issue_signals(data[data.date.eq("2026-11-20")], bundle, metadata,
                       archive_path=demo / "signals.sqlite3", signal_kind="historical_replay")
result = associate_results(prices, demo / "signals.sqlite3")
result.to_csv(demo / "signals_with_results.csv", index=False)
print(json.dumps({"signal_kind": "historical_replay", "signals": len(signal),
    "target_date": str(signal.target_date.iloc[0].date()), "model_sha256": metadata["model_sha256"],
    "prospective_sessions_added": 0, "results": result.result_status.value_counts().to_dict()}, indent=2))
