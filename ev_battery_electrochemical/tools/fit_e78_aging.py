"""Check actual E78 aging evidence; fit only when measured exposure evidence suffices."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from echem.aging_calibration import (  # noqa: E402
    AgingCalibrationError, RECORD_SCHEMA, aging_readiness_report, ingest_e78_exposure_csv,
)


def _output_path(value: Path) -> Path:
    target = value.expanduser().resolve()
    if not target.is_relative_to(ROOT) or target == ROOT:
        raise ValueError(f"Readiness report must be a file inside the new project: {ROOT}")
    return target


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "datasets/e78_diagnostics.json", help="Measured RPT records JSON, or the diagnostic summary (which remains insufficient without exposures/more RPTs)")
    parser.add_argument("--exposure-csv", type=Path, help="Explicit actual-exposure join for the diagnostic summary; required columns are in ingest_e78_exposure_csv's docstring")
    parser.add_argument("--output", type=Path, default=ROOT / "datasets/e78_aging_readiness.json")
    parser.add_argument("--describe-schema", action="store_true", help="Print the required actual measured-record fields without creating a fit")
    args = parser.parse_args(argv)
    if args.describe_schema:
        print(json.dumps(RECORD_SCHEMA, indent=2, ensure_ascii=False))
        return 0
    try:
        output = _output_path(args.output)
    except ValueError as exc:
        parser.error(str(exc))
    records = json.loads(args.input.read_text(encoding="utf-8"))
    try:
        if args.exposure_csv:
            records = ingest_e78_exposure_csv(records, args.exposure_csv)
        report = aging_readiness_report(records)
    except AgingCalibrationError as exc:
        report = {"schema_version": 1, "status": "blocked_not_an_aging_fit", "reason_code": exc.code, "reason": str(exc), "required_record_schema": RECORD_SCHEMA}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(output), "status": report["status"], "reason": report.get("reason")}, ensure_ascii=False))
    return 2 if report["status"] == "blocked_not_an_aging_fit" else 0


if __name__ == "__main__":
    raise SystemExit(main())
