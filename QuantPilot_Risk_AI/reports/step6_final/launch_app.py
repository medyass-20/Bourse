"""Launch a reversible local Streamlit profile. Original model paths stay untouched."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
ROOT = PROJECT.parent

parser = argparse.ArgumentParser()
parser.add_argument("--profile", type=Path, default=HERE / "runtime_demo.json")
parser.add_argument("--port", type=int, default=8516)
parser.add_argument("--serve", action="store_true")
args = parser.parse_args()
os.environ["QUANTPILOT_RUNTIME_CONFIG"] = str(args.profile.resolve())
for key in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[key] = "2"
if args.serve:
    sys.path.insert(0, str(PROJECT))
    sys.path.append(str(PROJECT / ".pytest_cache/test_dependencies"))
    from streamlit.web import cli
    sys.argv = ["streamlit", "run", str(PROJECT / "app.py"), "--server.address=127.0.0.1",
                f"--server.port={args.port}", "--server.headless=true", "--browser.gatherUsageStats=false",
                "--theme.base=light", "--theme.primaryColor=#426328", "--theme.backgroundColor=#FFFFFF",
                "--theme.secondaryBackgroundColor=#F2F6F1", "--theme.textColor=#26332D"]
    cli.main()
else:
    with (HERE / "streamlit.log").open("a", encoding="utf-8") as log:
        process = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "--serve", "--profile",
                    str(args.profile.resolve()), "--port", str(args.port)], cwd=ROOT,
                    stdout=log, stderr=log, creationflags=subprocess.CREATE_NO_WINDOW)
    (HERE / "server.json").write_text(json.dumps({"pid": process.pid, "port": args.port,
              "profile": str(args.profile.resolve()), "url": f"http://127.0.0.1:{args.port}"}, indent=2), encoding="utf-8")
    print(f"Streamlit PID {process.pid}: http://127.0.0.1:{args.port}")
