"""ID1 import, explicit physical filters, and bounded causal time alignment."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from .config import ROOT

# Broad physical plausibility bounds, declared rather than silently clipping.
SIGNALS = {
    4: ("speed_kph", 0, 170),
    15: ("ambient_temperature_c", -20, 50),
    56: ("auxiliary_power_w", 0, 20000),
    900: ("measured_soc_pct", 0, 100),
    1200: ("measured_pack_voltage_v", 250, 470),
    1208: ("measured_temp_min_c", -20, 60),
    1209: ("measured_temp_max_c", -20, 60),
    1272: ("measured_coolant_inlet_c", -20, 75),
    1273: ("measured_coolant_outlet_c", -20, 75),
}


def causal_align(series, times, maximum_age_s):
    """Never interpolate from future observations or fill across long outages."""
    series = series.dropna().sort_index()
    if series.empty:
        return pd.Series(np.nan, index=times)
    source = series.reset_index()
    source.columns = ["time", "value"]
    target = pd.DataFrame({"time": times})
    merged = pd.merge_asof(target, source, on="time", direction="backward",
                           tolerance=pd.Timedelta(seconds=maximum_age_s))
    return pd.Series(merged["value"].to_numpy(), index=times)


def prepare_sparse(source, destination, progress=print):
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    parts, rejected = [], {}
    parquet = pq.ParquetFile(source)
    for i, batch in enumerate(parquet.iter_batches(batch_size=500_000,
                                                  columns=["time", "value_id", "value"])):
        df = batch.to_pandas()
        df = df[df["value_id"].isin(SIGNALS)].copy()
        valid = np.zeros(len(df), dtype=bool)
        for value_id, (_, low, high) in SIGNALS.items():
            which = df["value_id"].eq(value_id).to_numpy()
            values = df["value"].to_numpy()
            good = np.isfinite(values) & (values >= low) & (values <= high)
            rejected[value_id] = rejected.get(value_id, 0)+int((which & ~good).sum())
            valid |= which & good
        df = df.loc[valid & df["time"].notna()].copy()
        df["second"] = df["time"].astype("int64")//1_000_000_000
        aggregate = df.groupby(["second", "value_id"])["value"].agg(["sum", "count", "min", "max"])
        parts.append(aggregate)
        if i % 10 == 0:
            progress(f"Prepare ID1: {min((i+1)*500_000, parquet.metadata.num_rows):,} rows")
    combined = pd.concat(parts).groupby(level=[0, 1]).agg(
        {"sum": "sum", "count": "sum", "min": "min", "max": "max"})
    combined["value"] = combined["sum"]/combined["count"]
    # Many voltage samples per second; reject bins with implausibly wide mixing.
    spread_bad = ((combined.index.get_level_values("value_id") == 1200) &
                  (combined["max"]-combined["min"] > 40))
    combined.loc[spread_bad, "value"] = np.nan
    wide = combined["value"].unstack("value_id").rename(
        columns={key: value[0] for key, value in SIGNALS.items()})
    wide.index = pd.to_datetime(wide.index, unit="s")
    wide.index.name = "time"
    wide = wide.sort_index()
    wide.to_parquet(destination / "clean_sparse_1s.parquet")
    quality = {
        "source_rows": parquet.metadata.num_rows, "one_second_rows": len(wide),
        "first_time": str(wide.index.min()), "last_time": str(wide.index.max()),
        "rejected_raw_values_by_id": rejected,
        "rejected_voltage_bins_spread_over_40v": int(spread_bad.sum()),
        "signal_bounds": {key: list(value) for key, value in SIGNALS.items()},
        "time_zone": "source timezone-naive; not assumed UTC",
        "current_available": False, "c_rate_available": False,
        "warning": "No measured current/C-rate/cell voltage/SOH in actual ID1 raw object.",
    }
    (destination / "quality.json").write_text(
        json.dumps(quality, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
    return wide, quality


def extract_trips(wide, destination, sample_s=5, maximum=48, progress=print):
    destination = Path(destination)
    trips_folder = destination / "trips"
    trips_folder.mkdir(parents=True, exist_ok=True)
    speed = wide["speed_kph"].dropna()
    session = (speed.index.to_series().diff().dt.total_seconds().fillna(0) > 30).cumsum()
    candidates = []
    tolerances = {"speed_kph": 3, "ambient_temperature_c": 40, "auxiliary_power_w": 10,
                  "measured_soc_pct": 20, "measured_pack_voltage_v": 3,
                  "measured_temp_min_c": 90, "measured_temp_max_c": 90,
                  "measured_coolant_inlet_c": 30, "measured_coolant_outlet_c": 30}
    for number, group in speed.groupby(session.to_numpy()):
        start, end = group.index.min().ceil(f"{sample_s}s"), group.index.max().floor(f"{sample_s}s")
        duration = (end-start).total_seconds()
        if not 180 <= duration <= 7200 or group.max() < 15:
            continue
        times = pd.date_range(start, end, freq=f"{sample_s}s")
        trace = pd.DataFrame(index=times)
        for column, age in tolerances.items():
            trace[column] = causal_align(wide.loc[start-pd.Timedelta(seconds=age):end, column],
                                          times, age)
        input_good = trace[["speed_kph", "ambient_temperature_c"]].notna().all(axis=1)
        # Retain a fully observed contiguous driving interval, never bridge an outage.
        blocks = input_good.ne(input_good.shift()).cumsum()
        runs = [part for _, part in trace[input_good].groupby(blocks[input_good])]
        if not runs:
            continue
        trace = max(runs, key=len).copy()
        if len(trace) < 37 or trace["measured_pack_voltage_v"].notna().mean() < 0.9:
            continue
        if trace["measured_soc_pct"].notna().mean() < 0.9:
            continue
        if not np.isfinite(trace["measured_soc_pct"].iloc[0]):
            continue
        duration = (trace.index[-1]-trace.index[0]).total_seconds()
        distance = float(np.trapezoid(trace["speed_kph"], dx=sample_s)/3600)
        if duration < 180 or distance < 0.5:
            continue
        # Median is used only for a missing auxiliary input; retain a quality flag.
        trace["auxiliary_power_missing"] = trace["auxiliary_power_w"].isna().astype(int)
        trace["auxiliary_power_w"] = trace["auxiliary_power_w"].fillna(700)
        trace["timestamp_s"] = (trace.index-trace.index[0]).total_seconds()
        record = {"session": int(number), "start": str(trace.index[0]), "end": str(trace.index[-1]),
                  "duration_s": duration, "distance_km": distance,
                  "initial_soc_pct": float(trace["measured_soc_pct"].iloc[0]),
                  "soc_change_pct": float(trace["measured_soc_pct"].iloc[-1]-
                                          trace["measured_soc_pct"].iloc[0]),
                  "mean_ambient_c": float(trace["ambient_temperature_c"].mean()),
                  "temperature_coverage": float(trace["measured_temp_max_c"].notna().mean()),
                  "_trace": trace}
        candidates.append(record)
    candidates.sort(key=lambda x: x["start"])
    if not candidates:
        raise ValueError("No sufficiently complete ID1 trip found; inspect quality filters")
    # Fixed chronological split, with evenly spaced samples within each split.
    cutoff = max(1, int(len(candidates)*0.7))
    training, validation = candidates[:cutoff], candidates[cutoff:]
    selected = []
    for label, records, quota in (("train", training, int(maximum*0.65)),
                                  ("holdout", validation, maximum-int(maximum*0.65))):
        indices = np.unique(np.linspace(0, max(0, len(records)-1), min(quota, len(records))).astype(int))
        for index in indices:
            record = records[index]
            trace = record.pop("_trace")
            filename = f"id1_{label}_{record['session']:04d}.csv"
            trace.to_csv(trips_folder / filename, index_label="source_time", encoding="utf-8-sig")
            record.update(split=label, file=str((trips_folder / filename).relative_to(ROOT)))
            selected.append(record)
    summary = {
        "candidate_sessions": len(candidates), "selected_sessions": len(selected),
        "split": "chronological 70/30 before within-split subsampling",
        "sample_period_s": sample_s, "trips": selected,
        "warning": "No measured battery current. Any replay current is model-derived, not a measurement.",
    }
    (destination / "trip_index.json").write_text(json.dumps(summary, indent=2)+"\n", encoding="utf-8")
    progress(f"ID1: {len(candidates)} candidate trips; exported {len(selected)} chronological train/holdout trips")
    return summary
