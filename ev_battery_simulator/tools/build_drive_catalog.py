"""Build compact speed-pattern templates from existing TRAIN data only.

Road labels are inferred from whole-trip speed statistics; source window
statistics remain separate so short windows are not falsely described as
independently labelled road observations. No battery targets enter this file.
"""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import json
import numpy as np
import pandas as pd
from evsim.config import ROOT


WINDOW_S = 180.0
BIN_S = 10.0
MIN_WINDOW_S = 60.0
MAX_TEMPLATES = 20


def speed_stats(frame):
    t = frame["timestamp_s"].to_numpy(dtype=float)
    v = frame["speed_kph"].to_numpy(dtype=float)
    duration = float(t[-1] - t[0])
    if duration <= 0:
        raise ValueError("Speed record duration must be positive")
    # Piecewise constant weights for fractions; trapezoidal integration for km.
    weights = np.diff(t)
    means = (v[:-1] + v[1:]) / 2
    distance = float(np.trapezoid(v, t) / 3600)
    return {
        "duration_s": duration,
        "distance_km": distance,
        "mean_speed_kph": float(distance * 3600 / duration),
        "p95_speed_kph": float(np.quantile(v, .95)),
        "stopped_fraction": float(np.sum(weights * (means < 1)) / duration),
        "high_speed_fraction": float(np.sum(weights * (means >= 80)) / duration),
        "max_speed_kph": float(np.max(v)),
    }


def road_class(stats):
    if (stats["p95_speed_kph"] <= 80
            and stats["high_speed_fraction"] < .05
            and stats["stopped_fraction"] >= .10):
        return "urban"
    if (stats["mean_speed_kph"] >= 80
            and stats["high_speed_fraction"] >= .50
            and stats["stopped_fraction"] <= .10):
        return "highway"
    return "general"


def bounded_window(frame, start, end):
    """Include interpolated endpoints only inside this record's available span."""
    t = frame["timestamp_s"].to_numpy(dtype=float)
    v = frame["speed_kph"].to_numpy(dtype=float)
    middle = (t > start) & (t < end)
    return pd.DataFrame({
        "timestamp_s": np.r_[start, t[middle], end],
        "speed_kph": np.r_[np.interp(start, t, v), v[middle], np.interp(end, t, v)],
    })


def window_templates(frame, source_file, prefix, trip_class, label_origin):
    records = []
    t = frame["timestamp_s"].to_numpy(dtype=float)
    v = frame["speed_kph"].to_numpy(dtype=float)
    start0, end0 = float(t[0]), float(t[-1])
    for start in np.arange(start0, end0, WINDOW_S):
        end = min(end0, float(start + WINDOW_S))
        if end - start < MIN_WINDOW_S:
            continue
        window = bounded_window(frame, float(start), end)
        stats = speed_stats(window)
        observed_max = stats["max_speed_kph"]
        # Entirely stationary/creeping windows cannot define a useful speed shape.
        if observed_max < 10 or stats["distance_km"] < .05:
            continue
        anchors = []
        for left in np.arange(start, end, BIN_S):
            right = min(end, float(left + BIN_S))
            values = v[(t >= left) & (t < right)]
            if not len(values):
                # Defensive only; the prepared records have 1s/5s coverage.
                values = np.array([np.interp(left, t, v)])
            median = float(np.median(values))
            quantized = 0.0 if median < 1 else float(max(5, 5 * np.floor(median / 5 + .5)))
            quantized = min(observed_max, quantized)
            fraction = float(round(quantized / observed_max, 8))
            hold = float(right - left)
            if anchors and anchors[-1]["speed_fraction"] == fraction:
                anchors[-1]["hold_s"] += hold
            else:
                anchors.append({"speed_fraction": fraction, "hold_s": hold})
        if not any(anchor["speed_fraction"] > 0 for anchor in anchors):
            continue
        stats["window_heuristic_class"] = road_class(stats)
        stats["source_trip_class"] = trip_class
        stats["source_classification_basis"] = label_origin
        records.append({
            "id": f"{prefix}_{int(round(start)):06d}_{int(round(end)):06d}",
            "source_file": source_file,
            "source_start_s": float(start),
            "source_end_s": end,
            "source_split": "train",
            "observed_max_speed_kph": observed_max,
            "stats": stats,
            "anchors": anchors,
        })
    return records


def spread(records, count):
    if len(records) <= count:
        return list(records)
    indices = np.linspace(0, len(records)-1, count).round().astype(int)
    return [records[i] for i in indices]


def build_catalog():
    index_path = ROOT / "datasets/tum_uds/prepared/trip_index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    pools = {"urban": [], "highway": [], "general": []}
    trip_classes = {name: [] for name in pools}
    all_id1 = []
    for trip in index["trips"]:
        if trip["split"] != "train":
            continue
        source = ROOT / trip["file"]
        frame = pd.read_csv(source, usecols=["timestamp_s", "speed_kph"])
        stats = speed_stats(frame)
        kind = road_class(stats)
        trip_classes[kind].append(int(trip["session"]))
        windows = window_templates(
            frame, source.relative_to(ROOT).as_posix(),
            f"id1_train_{trip['session']:04d}", kind, "whole_trip_speed_heuristic")
        pools[kind].extend(windows)
        all_id1.extend(windows)

    highway_file = ROOT / "calibration/Highway_15deg_1s.csv"
    highway = pd.read_csv(highway_file, usecols=["timestamp_s", "speed_kph"])
    total_reference_rows = len(highway)
    train_rows = int(total_reference_rows * .6)
    highway = highway.iloc[:train_rows].copy()
    reference_windows = window_templates(
        highway, highway_file.relative_to(ROOT).as_posix(),
        "reference_highway_train", "highway", "original_Highway_filename_first60pct")
    # Put reference windows first so the spread selection includes this source.
    pools["highway"] = reference_windows + pools["highway"]
    profiles = {
        "urban": spread(pools["urban"], MAX_TEMPLATES),
        "highway": spread(pools["highway"], MAX_TEMPLATES),
    }
    # General has deliberately mixed speed patterns, not merely a third pure-road label.
    general = (spread(pools["general"], 10)
               + spread(pools["urban"], 5)
               + spread(pools["highway"], 5))
    present = {r["id"] for r in general}
    if len(general) < MAX_TEMPLATES:
        general += spread([r for r in all_id1 + reference_windows if r["id"] not in present],
                          MAX_TEMPLATES - len(general))
    profiles["general"] = general[:MAX_TEMPLATES]
    if any(len(rows) < 3 for rows in profiles.values()):
        raise RuntimeError("Insufficient TRAIN templates for a three-mode catalog")

    result = {
        "schema_version": 1,
        "classification_rules": {
            "urban": {
                "whole_trip_p95_speed_kph_max": 80,
                "whole_trip_high_speed_80kph_fraction_lt": .05,
                "whole_trip_stopped_below1kph_fraction_min": .10,
            },
            "highway": {
                "whole_trip_mean_speed_kph_min": 80,
                "whole_trip_high_speed_80kph_fraction_min": .50,
                "whole_trip_stopped_below1kph_fraction_max": .10,
                "additional_reference": "original Highway_15deg filename; first60% rows only",
            },
            "general": "Mixed pool:10 mixed-trip +5 urban-trip +5 highway-trip windows where available",
            "window_s": WINDOW_S,
            "minimum_window_s": MIN_WINDOW_S,
            "median_bin_s": BIN_S,
            "speed_quantization_kph": 5,
            "selection": "Deterministic evenly spaced templates, maximum20/mode",
            "id1_train_sessions_by_inferred_class": trip_classes,
            "reference_train_rows": train_rows,
            "reference_total_rows": total_reference_rows,
            "reference_train_last_time_s": float(highway.timestamp_s.iloc[-1]),
            "available_windows_before_selection": {key: len(value) for key,value in pools.items()},
        },
        "limitations": [
            "ID1 urban/highway labels are inferred from whole-trip speed statistics, not verified road labels.",
            "Short windows can have a different speed composition; actual window statistics and heuristic class are recorded.",
            "The additional reference file is labelled Highway by its original dataset; only its first60% TRAIN rows are used.",
            "Anchors are quantized10s median speed patterns, not exact raw driving replay.",
            "Input source timing is1s for the reference and5s for ID1; subsecond maneuvers are not measured.",
            "The downstream generator changes speeds/timing and adds user maneuvers, so generated output is synthetic.",
            "No measured voltage/current/SOC/temperature target values are included in this catalog.",
            "Terrain grade is not known and is not derived from these speed patterns.",
        ],
        "profiles": profiles,
    }
    return result


def main():
    result = build_catalog()
    target = ROOT / "calibration/drive_catalog.json"
    target.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)+"\n",
                      encoding="utf-8")
    print(target)
    print("Profile counts:", {mode: len(rows) for mode, rows in result["profiles"].items()})
    print("Source classes:", result["classification_rules"]["id1_train_sessions_by_inferred_class"])
    print("Available windows:", result["classification_rules"]["available_windows_before_selection"])


if __name__ == "__main__":
    main()
