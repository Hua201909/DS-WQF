from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from dswqf.config import load_config

config_path = sys.argv[1] if len(sys.argv) > 1 else "configs/experiment.yaml"
config = load_config(config_path)
failed = False
for station in config["stations"]:
    print(f"\n[{station['name']}]")
    for key in ("train_file", "test_file"):
        path = Path(station[key])
        ok = path.is_file()
        print(f"{'OK' if ok else 'MISSING'} {key}: {path}")
        failed = failed or not ok
if failed:
    raise SystemExit("One or more station workbooks are missing.")
print("\nAll configured station workbooks are present.")
