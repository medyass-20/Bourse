from hashlib import sha256
import json
from pathlib import Path

project = Path("QuantPilot_Risk_AI")
preparation = project / "experiments/step5_preparation"
manifest = json.loads((preparation / "manifest.json").read_text(encoding="utf-8"))
for root, key in ((preparation, "files_sha256"), (project, "code_sha256")):
    for relative, expected in manifest[key].items():
        path = root / relative
        data = path.read_bytes()
        if sha256(data).hexdigest() == expected:
            continue
        crlf = data.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
        if sha256(crlf).hexdigest() != expected:
            raise SystemExit(f"Le fichier publié ne correspond pas au manifeste : {path}")
        path.write_bytes(crlf)
