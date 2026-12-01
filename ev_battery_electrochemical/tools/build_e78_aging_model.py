"""Build E78 measured-scenario curves only after complete source integration."""
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from echem.aging_calibration import build_e78_scenario_model


def main():
    checkups = json.loads((ROOT / "datasets/e78_aging_checkups.json").read_text(encoding="utf-8"))
    inventory = json.loads((ROOT / "datasets/raw_e78_aging/inventory.json").read_text(encoding="utf-8"))
    files = {"commuter": "commuter_scenario", "highway": "highway_scenario", "constant_1c": "1C1C_cycling"}
    exposures = {}
    for key, name in files.items():
        path = ROOT / f"datasets/e78_aging_exposure_{name}.json"
        if path.exists():
            exposures[key] = json.loads(path.read_text(encoding="utf-8"))
    artifact = build_e78_scenario_model(checkups, exposures, inventory)
    output = ROOT / "datasets/e78_aging_model.json"
    temporary = output.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(artifact, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(output)
    print(json.dumps({"status": artifact["status"], "profiles": list(artifact["profiles"]), "pending": artifact["pending"], "validation": {k: v["validation"] for k, v in artifact["profiles"].items()}}, ensure_ascii=False), flush=True)
    return 0 if not artifact["pending"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
