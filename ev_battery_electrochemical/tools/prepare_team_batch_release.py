"""Build the isolated Linux release for the team single-cell batch preflight."""

from __future__ import annotations

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from tarfile import TarInfo, open as open_tar


ROOT = Path(__file__).resolve().parents[2]
SOURCES = (
    "team_twin_bridge.py",
    "team_twin_pilot_import.py",
    "team_twin_batch.py",
    "team_twin_diagnostics.py",
    "team_twin_integrated.py",
    "team_twin_delivery.py",
    "team_twin_ocv.py",
    "capstone_dfn.py",
    "gp_dfn_mechanism_export.py",
    "gp_pybamm_pilot.py",
    "gp_capstone_study.py",
    "gp_capstone_campaign.py",
    "gp_capstone_selector.py",
    "ev_battery_electrochemical/echem/__init__.py",
    "ev_battery_electrochemical/echem/engine.py",
    "ev_battery_electrochemical/echem/checkpoint.py",
    "ev_battery_electrochemical/echem/parameters.py",
    "ev_battery_simulator/evsim/__init__.py",
    "ev_battery_simulator/evsim/durable_journal.py",
)
FIXTURES = {
    "_review_lg_m50t_zip/evidence/physical_BOL_fit_v3/report.json": (
        "_review_lg_m50t_zip/evidence/physical_BOL_fit_v3/report.json",
        "5c084ce3053409123aa572620427debddef5ebbd437f2b4497057d49df77e7fb",
    ),
    "fixtures/team_twin_input.csv": (
        "work/team_twin_sources/team_twin_input.csv",
        "0baeecc33a4d468cb16f12cedb2fd529e695f343685024e1791596c80cbc747d",
    ),
}
REQUIREMENTS = """\
pybamm==26.10.1.1
pybammsolvers==0.11.1
numpy==2.5.4
scipy==1.18.1
casadi==3.8.1
scikit-learn==1.9.1
joblib==1.6.0
threadpoolctl==3.8.0
"""
SMOKE_PLAN = {
    "schema_version": 1,
    "cases": [
        {
            "case_id": case_id, "initial_soc": 0.5, "initial_temperature_c": ambient,
            "ambient_temperature_c": ambient, "charge_current_a": current,
            "charge_duration_s": 25, "rest_after_charge_s": 7,
            "discharge_current_a": current, "discharge_duration_s": 25,
            "rest_after_discharge_s": 7,
        }
        for case_id, ambient, current in (("warm_gentle", 25, 0.5), ("cool_higher", 15, 1.25))
    ],
}
BOOTSTRAP = """\
#!/usr/bin/env bash
set -euo pipefail
umask 077
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
test "$(uname -s)" = Linux
if (( $# > 1 )) || { (( $# == 1 )) && [[ $1 != --smoke ]]; }; then
    printf 'Usage: bash bootstrap.sh [--smoke]\\n' >&2
    exit 2
fi
sha256sum --check --quiet SHA256SUMS
space_bytes=$(df -PB1 -- . | awk 'NR == 2 {print $4}')
if [[ ! $space_bytes =~ ^[0-9]+$ ]] || (( space_bytes < 4294967296 )); then
    printf 'The release filesystem needs at least 4 GiB free for preflight.\\n' >&2
    exit 1
fi
existing_python="$HOME/battery-simulator/.internal/.venv313/bin/python"
if [[ ! -x "$existing_python" ]]; then
    existing_python=python3
fi
base_python=${BATTERY_BATCH_PYTHON:-$existing_python}
"$base_python" -c 'import sys; assert sys.version_info[:2] in {(3, 12), (3, 13)}, sys.version'
export PYBAMM_DISABLE_TELEMETRY=true
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
if [[ ! -x .venv/bin/python ]]; then
    "$base_python" -m venv .venv
fi
python=.venv/bin/python
"$python" -m pip install --disable-pip-version-check --no-cache-dir --only-binary=:all: -r requirements.txt
"$python" -m pip check
"$python" -m pip freeze --local > installed-dependencies.txt
"$python" -c 'import sys, os, sqlite3, pybamm, numpy, scipy; import team_twin_batch, team_twin_bridge; print({"python": sys.version.split()[0], "cores": len(os.sched_getaffinity(0)), "sqlite": sqlite3.sqlite_version, "pybamm": pybamm.__version__, "numpy": numpy.__version__, "scipy": scipy.__version__})'
if (( $# == 1 )); then
    smoke=$(mktemp -d "$PWD/smoke.XXXXXX")
    printf 'Smoke output: %s\\n' "$smoke"
    batch_flags=(--workers 2 --min-free-gib 4 --min-available-memory-gib 2 --parameter-profile m50t_kirkaldy_c_bol_v3 --compare-rest --integrated-export)
    "$python" team_twin_bridge.py fixtures/team_twin_input.csv "$smoke/bridge" \\
        --initial-soc 0.98 --initial-temperature-c 24.355509 --ambient-temperature-c 25 --current-hold left --rows 12 --parameter-profile m50t_kirkaldy_c_bol_v3
    "$python" team_twin_batch.py fixtures/smoke_plan.json "$smoke/resumed" --target-cycles 1 "${batch_flags[@]}"
    "$python" team_twin_batch.py fixtures/smoke_plan.json "$smoke/resumed" --target-cycles 2 "${batch_flags[@]}"
    "$python" team_twin_batch.py fixtures/smoke_plan.json "$smoke/continuous" --target-cycles 2 "${batch_flags[@]}"
    "$python" verify_smoke.py "$smoke"
fi
"""


def build(output: Path) -> str:
    members = {name: (ROOT / name).read_bytes() for name in SOURCES}
    for name, (source, expected) in FIXTURES.items():
        data = (ROOT / source).read_bytes()
        if sha256(data).hexdigest() != expected:
            raise ValueError(f"Preflight fixture does not match the team receipt: {source}")
        members[name] = data
    members["requirements.txt"] = REQUIREMENTS.encode()
    members["bootstrap.sh"] = BOOTSTRAP.encode()
    members["fixtures/smoke_plan.json"] = (json.dumps(SMOKE_PLAN, indent=2) + "\n").encode()
    members["verify_smoke.py"] = Path(__file__).with_name("verify_team_batch_smoke.py").read_bytes()
    members["SHA256SUMS"] = "".join(f"{sha256(data).hexdigest()}  {name}\n"
                                   for name, data in sorted(members.items())).encode()
    output.parent.mkdir(parents=True, exist_ok=True)
    with open_tar(output, "x:gz", compresslevel=6) as archive:
        for name, data in sorted(members.items()):
            member = TarInfo(name)
            member.size = len(data)
            archive.addfile(member, BytesIO(data))
    return sha256(output.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(f"{build(args.output)}  {args.output.resolve()}")


if __name__ == "__main__":
    main()
