"""Run the real prospective monitor using installed packages and isolated calendar dependency if needed."""
import os
from pathlib import Path
import runpy
import sys

project = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(project.parent))
sys.path.append(str(project / ".pytest_cache/test_dependencies"))
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
runpy.run_module("QuantPilot_Risk_AI.risk_ai.step6_followup", run_name="__main__")
