from pathlib import Path
import sys
import numpy as np
import pandas as pd

release = Path.cwd()
sys.path.insert(0, str(release))
from QuantPilot_Risk_AI.risk_ai.inference import load_bundle, predict_frame
from QuantPilot_Risk_AI.risk_ai.presentation import read_archive
from QuantPilot_Risk_AI.risk_ai.step5_preparation import verify_preparation
from QuantPilot_Risk_AI.risk_ai.step6_followup import selected_model

verify_preparation()
seed = release / "reports/qpai-prospective-2026-12-14/prospective"
archived = read_archive(seed / "signals.sqlite3").set_index("ticker").sort_index()
data = pd.read_parquet(seed / "snapshot_2026-12-11/risk_dataset.parquet")
data = data.loc[pd.to_datetime(data.date).eq(pd.Timestamp("2026-12-11"))].copy()
bundle, metadata = load_bundle(selected_model() / "latest.joblib")
calculated = predict_frame(data, bundle, metadata, signal_date="2026-12-11").set_index("ticker").sort_index()
assert len(archived) == 100 and archived.index.tolist() == calculated.index.tolist()
np.testing.assert_allclose(calculated.high_amplitude_score, archived.high_amplitude_score, rtol=1e-9, atol=1e-10)
print("Manifeste vérifié et 100 scores du lot d’origine reproduits.")
