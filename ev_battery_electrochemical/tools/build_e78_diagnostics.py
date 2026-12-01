"""Extract the pinned legacy E78 raw files into the new project's dataset only."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from echem.data_e78 import build_e78_summary  # noqa: E402


def _new_project_output(value: str | Path) -> Path:
    output = Path(value).expanduser().resolve()
    if not output.is_relative_to(ROOT) or output == ROOT:
        raise ValueError(f"Output must be a file inside the new electrochemical project: {ROOT}")
    return output


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-dir", type=Path,
        default=ROOT.parent / "ev_battery_simulator/datasets/id3_aging/e78_checkups/m1748915",
        help="Read-only source directory containing highway_scenario and checksums.sha512",
    )
    parser.add_argument("--output", type=Path, default=ROOT / "datasets/e78_diagnostics.json")
    args = parser.parse_args(argv)
    try:
        output = _new_project_output(args.output)
    except ValueError as exc:
        parser.error(str(exc))
    summary = build_e78_summary(args.source_dir)
    encoded = json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(encoded, encoding="utf-8")
    print(json.dumps({"output": str(output), "status": summary["status"], "comparison": summary["comparison"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
