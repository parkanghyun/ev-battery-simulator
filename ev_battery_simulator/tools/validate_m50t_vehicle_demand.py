"""Check the virtual vehicle's power request on fixed, measured ID.3 traces."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from validate_dfn_vehicle_recalibration import interval_average
from validate_dfn_measured_replay import energy, metrics
from evsim.vehicle import drive_demand


ROOT = Path(__file__).resolve().parents[1]
# Existing chronological replay and separate 30 °C final windows.
WINDOWS = {
    "Highway_15deg": ((6400, 6520),),
    "Highway_30deg": ((1500, 1680), (2700, 2880), (3900, 4080), (5100, 5280), (6300, 6480)),
}


def compare(path, windows, vehicle):
    source = json.loads(path.with_suffix(".csv.source.json").read_text(encoding="utf-8"))
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    if sha != source["sha256"]:
        raise ValueError(f"Source checksum differs for {path.name}")
    time, speed, current, voltage, aux = pd.read_csv(path, usecols=[
        "time", "vehicle_speed", "hv_battery_current", "hv_battery_voltage_x", "hv_aux_power"
    ])[["time", "vehicle_speed", "hv_battery_current", "hv_battery_voltage_x", "hv_aux_power"]].to_numpy(float).T
    time = (time-time[0])/1000
    power = -current*voltage
    if not np.all(np.diff(time)>0) or not np.isfinite([time, speed, power, aux]).all():
        raise ValueError(f"Invalid source samples in {path.name}")
    results = []
    for start, end in windows:
        if time[0]>start or time[-1]<end:
            raise ValueError(f"Fixed window outside {path.name}")
        requested, measured, window_speed = [], [], np.interp(np.arange(start, end+1), time, speed)
        for second, (speed_start, speed_end) in enumerate(zip(window_speed, window_speed[1:]), start):
            first = np.searchsorted(time, second, side="right")-1
            last = np.searchsorted(time, second+1, side="left")+1
            timestamps = time[first:last]
            aux_w = interval_average(timestamps, aux[first:last], second, second+1)
            vehicle["auxiliary_power_w"] = max(0., aux_w+vehicle["auxiliary_offset_w"])
            requested.append(drive_demand(vehicle, speed_start, speed_end, 0., 1.)["requested_battery_power_w"])
            measured.append(interval_average(timestamps, power[first:last], second, second+1))
        native = {
            name: interval_average(time, values, start, end)*(end-start)/3.6e6
            for name, values in (("net_kwh", power), ("discharge_kwh", np.maximum(power, 0.)),
                                 ("charge_kwh", np.maximum(-power, 0.)))
        }
        result = energy(requested, np.ones(end-start))
        results.append(dict(start_s=start, end_s=end,
            distance_km=float(np.trapezoid(window_speed)/3600),
            reference_native=native, request=result,
            signed_mean_power_w=metrics(requested, measured)))
    by_source = {}
    for key in ("discharge_kwh", "charge_kwh", "net_kwh"):
        measured = sum(w["reference_native"][key] for w in results)
        requested = sum(w["request"][key] for w in results)
        by_source[key] = dict(measured=measured, requested=requested,
            delta_pct=100*(requested-measured)/abs(measured) if abs(measured)>1e-12 else None)
    return dict(source_sha256=sha, source_catalogue=source["source_catalogue"],
                windows=results, summed_energy=by_source)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cfg = ROOT/"configs/m50t_dfn.json"
    vehicle = json.loads(cfg.read_text(encoding="utf-8"))["vehicle"]
    report = dict(scope="Vehicle battery power request before pack BMS and thermal cooling load, "
                        "compared with ID.3 dynamometer measurements. Fixed windows, no refitting.",
        requested_energy_basis="one-second mean-speed vehicle demand, native interval-mean auxiliary",
        measured_energy_basis="trapezoidal native signed pack V*I; sign split before integration",
        config_sha256=hashlib.sha256(cfg.read_bytes()).hexdigest(),
        sources={source: compare(ROOT/"datasets/id3_reference"/(source+".csv"), windows, dict(vehicle))
                 for source, windows in WINDOWS.items()})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
