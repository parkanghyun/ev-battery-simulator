"""Short real-E78-candidate CLI restart acceptance, isolated from legacy runs."""
from __future__ import annotations

import csv
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def invoke(config, output, *extra, expect=0):
    result = subprocess.run(
        [sys.executable, "-B", str(ROOT / "run_dfn.py"), "--config", str(config),
         "--output", str(output), *extra], cwd=ROOT, capture_output=True, text=True,
        encoding="utf-8", errors="replace", env={**os.environ, "PYTHONIOENCODING": "utf-8",
        "PYTHONDONTWRITEBYTECODE": "1", "PYBAMM_DISABLE_TELEMETRY": "true"})
    if (expect == 0 and result.returncode != 0) or (expect != 0 and result.returncode == 0):
        raise RuntimeError(result.stdout + "\n" + result.stderr)
    return result


def main():
    base = ROOT / "outputs" / ("restart_acceptance_" + datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f"))
    base.mkdir(parents=True, exist_ok=False)
    config = ROOT / "configs/e78_reference.json"
    full, resumed = base / "full", base / "resumed"
    invoke(config, full)
    invoke(config, resumed, "--max-steps", "3")
    partial = json.loads((resumed / "receipt.json").read_text(encoding="utf-8"))
    invoke(config, resumed, "--resume")
    checkpoints = [json.loads((folder / "private/checkpoint.json").read_text(encoding="utf-8"))
                   for folder in (full, resumed)]
    state_error = max(abs(a - b) for a, b in zip(checkpoints[0]["y"], checkpoints[1]["y"]))
    derivative_error = max(abs(a - b) for a, b in zip(checkpoints[0]["yp"], checkpoints[1]["yp"]))
    observed = []
    for folder in (full, resumed):
        with (folder / "observations.csv").open(encoding="utf-8-sig", newline="") as stream:
            observed.append(list(csv.DictReader(stream)))
    if observed[0] != observed[1] or state_error > 1e-10 or derivative_error > 1e-10:
        raise AssertionError("Restart trajectory does not match uninterrupted simulation.")
    protected = [resumed / name for name in ("receipt.json", "metadata.json", "observations.csv", "private/checkpoint.json")]
    before = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in protected}
    changed = json.loads(config.read_text(encoding="utf-8"))
    changed["protocol"][0]["duration_s"] += 1
    changed_config = base / "wrong_protocol.json"
    changed_config.write_text(json.dumps(changed), encoding="utf-8")
    invoke(changed_config, resumed, "--resume", expect=1)
    after = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in protected}
    if before != after:
        raise AssertionError("Rejected incompatible resume modified stored artifacts.")
    report = {"passed": True, "profile": "E78_effective_DFN_candidate",
              "partial_time_s": partial["time_s"], "final_time_s": checkpoints[0]["time_s"],
              "rows": len(observed[0]), "observation_rows_exact_match": True,
              "full_state_max_abs_error": state_error, "state_derivative_max_abs_error": derivative_error,
              "rejected_resume_preserved_existing_artifacts": True,
              "meaning": "numerical persistence acceptance only; not E78 predictive or aging validation"}
    (base / "acceptance.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({**report, "report_directory": str(base)}, ensure_ascii=True))


if __name__ == "__main__":
    main()
