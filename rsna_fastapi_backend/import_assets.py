"""Import original assets from the user's completed Colab ZIP, not from the web."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("archive", type=Path, help="RSNA_Research_App_Complete.zip")
args = parser.parse_args()

def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

with zipfile.ZipFile(args.archive) as archive, tempfile.TemporaryDirectory() as tmp:
    staging = Path(tmp)
    names = archive.namelist()
    candidates = [n for n in names if n.endswith("models/configuration.json")]
    if len(candidates) != 1:
        raise SystemExit("Could not uniquely locate models/configuration.json.")
    prefix = candidates[0].removesuffix("models/configuration.json")
    config = json.loads(archive.read(candidates[0]))
    if set(config["models"]) != {"M1", "M2", "M3", "M4"}:
        raise SystemExit("Expected M1-M4 only.")
    wanted = ["models/configuration.json", "models/demographic_background.json"]
    for model, settings in config["models"].items():
        if settings["protocol"] != "60_30_10" or settings["seed"] != 42:
            raise SystemExit(f"{model}: wrong experiment.")
        if settings["weights_file"] != f"{model}_weights.pt":
            raise SystemExit(f"{model}: unexpected weight filename.")
        wanted.append(f"models/{model}_weights.pt")
    for sample in ["validation_case.png", "validation_case.json"]:
        if prefix + "samples/" + sample in names:
            wanted.append("samples/" + sample)
    for rel in wanted:
        if prefix + rel not in names:
            raise SystemExit(f"Original file missing from ZIP: {rel}. Use the final completed Colab export.")
        target = staging / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        with archive.open(prefix + rel) as src, target.open("wb") as dst:
            shutil.copyfileobj(src, dst)
    for model, settings in config["models"].items():
        if digest(staging / "models" / settings["weights_file"]) != settings["weights_sha256"]:
            raise SystemExit(f"{model}: checksum mismatch. No assets imported.")
    bg = json.loads((staging / "models/demographic_background.json").read_text())
    if (bg["protocol"], bg["seed"], bg["source"], bg["features"]) != (
        "60_30_10", 42, "training patients only", ["age_scaled", "sex_numeric"]
    ) or len(bg["values"]) != 100:
        raise SystemExit("Incorrect SHAP background. No assets imported.")
    # Never replace differing existing files automatically.
    for rel in wanted:
        dest = ROOT / rel
        if dest.exists() and digest(dest) != digest(staging / rel):
            raise SystemExit(f"Different file already exists: {rel}. Move it aside before importing.")
    for rel in wanted:
        dest = ROOT / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            shutil.copy2(staging / rel, dest)
        print("Ready:", rel)
print("Original model checksums and background metadata verified. Run verify_windows.cmd for real-model checks.")
