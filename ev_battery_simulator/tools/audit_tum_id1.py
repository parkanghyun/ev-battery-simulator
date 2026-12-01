"""Streaming audit of every raw ID1 row; no changes to downloaded data."""
import csv
import json
import math
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]


def main():
    base = ROOT / "datasets/tum_uds"
    output = base / "audit"
    output.mkdir(parents=True, exist_ok=True)
    source = pq.ParquetFile(base / "raw/ID1.parquet")
    overview = {}
    with (base / "value_overview.csv").open(encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            overview[int(row["value_id"])] = row
    stats = {}
    for batch_i, batch in enumerate(source.iter_batches(batch_size=500_000)):
        df = batch.to_pandas()
        for value_id, group in df.groupby("value_id"):
            key = int(value_id)
            values = group["value"].to_numpy()
            finite = values[np.isfinite(values)]
            state = stats.setdefault(key, {
                "value_id": key, "name": overview.get(key, {}).get("variable_name", "UNLISTED"),
                "unit": overview.get(key, {}).get("unit", "UNKNOWN"),
                "rows": 0, "nonfinite_rows": 0, "minimum": math.inf, "maximum": -math.inf,
                "first_time": None, "last_time": None, "_sample": []})
            state["rows"] += len(group)
            state["nonfinite_rows"] += len(values)-len(finite)
            if len(finite):
                state["minimum"] = min(state["minimum"], float(finite.min()))
                state["maximum"] = max(state["maximum"], float(finite.max()))
                sample = finite[::max(1, len(finite)//100)]
                state["_sample"].extend(float(x) for x in sample[:100])
            start, end = str(group["time"].min()), str(group["time"].max())
            state["first_time"] = min(state["first_time"], start) if state["first_time"] else start
            state["last_time"] = max(state["last_time"], end) if state["last_time"] else end
        if batch_i % 10 == 0:
            print(f"Scanned {min((batch_i+1)*500_000, source.metadata.num_rows):,} rows", flush=True)
    for state in stats.values():
        sample = state.pop("_sample")
        state["sampled_percentiles_1_50_99"] = np.percentile(sample, [1, 50, 99]).tolist() if sample else None
        if not math.isfinite(state["minimum"]):
            state["minimum"] = state["maximum"] = None
    records = [stats[key] for key in sorted(stats)]
    report = {"source": "ID1.parquet", "rows": source.metadata.num_rows,
              "row_groups": source.metadata.num_row_groups, "schema": str(source.schema_arrow),
              "signals": records,
              "notes": ["Percentiles are a deterministic bounded sample, not exact full-data quantiles.",
                        "Timestamps are timezone-naive in source; no UTC timezone is inferred.",
                        "Signal IDs absent from value_overview require separate source definitions."]}
    (output / "signal_inventory.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    with (output / "signal_inventory.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    for record in records:
        print(f"{record['value_id']:4} {record['name']:32} n={record['rows']:>9,} "
              f"range={record['minimum']}..{record['maximum']} "
              f"sample_quantiles={record['sampled_percentiles_1_50_99']}", flush=True)


if __name__ == "__main__":
    main()
