"""Execute the prepared notebook locally after its read-only preflight succeeds."""
import copy
from contextlib import redirect_stdout
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback

for variable in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[variable] = "2"
sys.stdout.reconfigure(encoding="utf-8")
PREP_DIR = Path(__file__).resolve().parent
PROJECT_DIR = PREP_DIR.parents[1]
ROOT = PROJECT_DIR.parent
sys.path.insert(0, str(PROJECT_DIR))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for stream in self.streams:
            stream.write(text)
            stream.flush()
        return len(text)

    def flush(self):
        for stream in self.streams:
            stream.flush()


def main():
    resume = json.loads((PREP_DIR / "resume.json").read_text(encoding="utf-8"))
    manifest = json.loads((PREP_DIR / "manifest.json").read_text(encoding="utf-8"))
    run_dir = PREP_DIR / manifest["run_directory"]
    run_dir.mkdir(parents=True, exist_ok=True)
    if (run_dir / "execution_summary.json").exists():
        raise RuntimeError("Completed execution already present; refusing to overwrite its results.")
    notebook_path = PROJECT_DIR / "train_risk_step5_prepared.ipynb"
    if digest(notebook_path) != resume["resume"]["notebook_sha256"]:
        raise RuntimeError("Prepared notebook differs from the verified resume point.")
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    protected = {}
    for base in [ROOT / "data", ROOT / "models", PROJECT_DIR]:
        for path in base.rglob("*"):
            if (path.is_file() and run_dir not in path.parents
                    and not any(p in [".pytest_cache", "__pycache__"] for p in path.parts)):
                protected[str(path)] = digest(path)
    protected[str(ROOT / "src/ingestion.py")] = digest(ROOT / "src/ingestion.py")
    (run_dir / "protected_before.json").write_text(json.dumps(protected, indent=2), encoding="utf-8")
    status = {"status": "preflight", "phase": "notebook_cell_4", "environment": "local CPU",
              "colab": "No connected Colab runtime; google.colab is unavailable locally",
              "experiment_fingerprint": manifest["experiment_fingerprint"], "RUN_TRAINING": False}

    def save_status():
        (run_dir / "execution_resume.json").write_text(json.dumps(status, indent=2), encoding="utf-8")

    save_status()
    scope = {"__name__": "__main__", "PREP_DIR": PREP_DIR, "RUN_TRAINING": False}
    executed = copy.deepcopy(notebook)
    for cell in executed["cells"]:
        if cell["cell_type"] == "code":
            cell["outputs"] = []
            cell["execution_count"] = None
    started = time.monotonic()
    with (run_dir / "execution.log").open("a", encoding="utf-8") as logfile, redirect_stdout(Tee(sys.stdout, logfile)):
        try:
            print("Preflight: executing original notebook cell 4 with RUN_TRAINING=False", flush=True)
            exec(compile("".join(notebook["cells"][4]["source"]), "notebook_cell_4", "exec"), scope)
            assert scope["RUN_TRAINING"] is False
            print("Preflight passed. Local environment matches the frozen lock exactly.", flush=True)
            from risk_ai import modeling
            original_predict = modeling._fit_predict
            original_bundle = modeling._fit_bundle

            def log_predict(name, train, valid, q):
                print(f"Validation: {name}; train={len(train)}; valid={len(valid)}; valid_start={valid.date.min().date()}; q={q}", flush=True)
                result = original_predict(name, train, valid, q)
                print(f"Validation done: {name}", flush=True)
                return result

            def log_bundle(name, data, q):
                print(f"Final fit: {name}; n={len(data)}; last_target={data.target_date.max().date()}; q={q}", flush=True)
                result = original_bundle(name, data, q)
                print(f"Final fit done: {name}", flush=True)
                return result

            # Logging only: delegate to the exact frozen functions without parameter changes.
            modeling._fit_predict = log_predict
            modeling._fit_bundle = log_bundle
            scope["RUN_TRAINING"] = True
            status.update(status="running", RUN_TRAINING=True)
            for number, phase in [(6, "validation_and_selection"), (7, "historical_test_and_final_refit")]:
                status["phase"] = phase
                save_status()
                print(f"Executing original notebook cell {number}: {phase}", flush=True)
                exec(compile("".join(notebook["cells"][number]["source"]), f"notebook_cell_{number}", "exec"), scope)
                executed["cells"][number]["execution_count"] = number
            from risk_ai.step5_preparation import verify_preparation
            verify_preparation(PREP_DIR)
            changed = [path for path, sha in protected.items() if digest(path) != sha]
            if changed:
                raise RuntimeError(f"Protected files changed: {changed}")
            import pandas as pd
            from risk_ai.inference import load_bundle
            for stem in ["evaluation", "latest"]:
                load_bundle(run_dir / "models" / f"{stem}.joblib")
            summary = {"status": "complete", "environment": "local CPU matching exact lock",
                       "colab": status["colab"], "elapsed_seconds": time.monotonic() - started,
                       "experiment_fingerprint": manifest["experiment_fingerprint"],
                       "selected_model": scope["selected_model"],
                       "validation_summary": scope["validation_summary"].to_dict("records"),
                       "test_metrics": scope["test_table"].to_dict("records"),
                       "decision": scope["decision"], "protected_files_unchanged": len(protected),
                       "models_sha256": {stem: digest(run_dir / "models" / f"{stem}.joblib") for stem in ["evaluation", "latest"]},
                       "limitations": manifest["limitations"], "streamlit_model_unchanged": True}
            (run_dir / "execution_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
            executed["metadata"]["local_execution"] = summary
            executed["cells"][4]["execution_count"] = 4
            executed["cells"][4]["outputs"] = [{"output_type": "stream", "name": "stdout", "text": ["Preflight passed with RUN_TRAINING=False; exact local environment lock verified.\n"]}]
            executed["cells"][6]["outputs"] = [{"output_type": "stream", "name": "stdout", "text": [scope["validation_summary"].to_string(index=False) + "\n"]}]
            executed["cells"][7]["outputs"] = [{"output_type": "stream", "name": "stdout", "text": [scope["test_table"].to_string(index=False) + "\n"]}]
            (run_dir / "executed_notebook.ipynb").write_text(json.dumps(executed, indent=2), encoding="utf-8")
            status.update(status="complete", phase="verified", elapsed_seconds=summary["elapsed_seconds"])
            save_status()
            print("Execution complete. Existing Streamlit model and all protected files unchanged.", flush=True)
        except Exception as exc:
            status.update(status="failed", error=repr(exc), traceback=traceback.format_exc())
            save_status()
            traceback.print_exc()
            raise


if __name__ == "__main__":
    main()
