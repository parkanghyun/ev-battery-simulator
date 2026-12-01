"""Fast aging-only reference preview; not a repeated full EV/2RC/BMS simulation.

Repeats an explicitly stated fixed daily SOC/current/temperature pattern. It
produces daily aging summaries, not OBD telemetry or training-ready BMS labels.
"""
from __future__ import annotations
import argparse
import csv
import datetime as dt
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evsim.aging import CellAgingModel


def preview(years=1., daily_efc=.5, storage_soc=.8, storage_temperature_c=25., active_temperature_c=30., c_rate=1.):
    if not (0 < years <= 20 and 0 <= daily_efc <= storage_soc <= 1 and 0 < c_rate <= 2):
        raise ValueError("Use 0<years<=20, 0<=daily EFC<=storage SOC<=1, and 0<C-rate<=2")
    active_s = 3600*daily_efc/c_rate
    if 2*active_s >= 86400:
        raise ValueError("The daily charge and discharge do not fit into one day")
    m = CellAgingModel([78.])
    t = 0.
    m.update(0, [storage_soc], [storage_temperature_c], [0.], "park")
    rows = []
    for day in range(1, round(years*365)+1):
        if active_s:
            t += active_s
            m.update(t, [storage_soc-daily_efc], [active_temperature_c], [78*c_rate], "drive")
            m.flush()
            t += active_s
            m.update(t, [storage_soc], [active_temperature_c], [-78*c_rate], "charge")
            m.flush()
        t += 86400-2*active_s
        m.update(t, [storage_soc], [storage_temperature_c], [0.], "park")
        m.flush()
        rows.append({"day": day, "age_years": day/365,
                     "efc_discharge": float(m.efc_discharge[0]),
                     "aging_throughput_efc": float(m.aging_throughput_efc[0]),
                     "capacity_retention_pct": float(m.q_retention[0]*100),
                     "dc_resistance_ratio": float(m.resistance_multiplier[0])})
    return m, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--years", type=float, default=1.)
    parser.add_argument("--daily-efc", type=float, default=.5)
    parser.add_argument("--storage-soc", type=float, default=.8)
    parser.add_argument("--storage-temperature-c", type=float, default=25.)
    parser.add_argument("--active-temperature-c", type=float, default=30.)
    parser.add_argument("--c-rate", type=float, default=1.)
    parser.add_argument("--out", type=Path, default=ROOT/"outputs/lifetime_aging_preview")
    args = parser.parse_args()
    m, rows = preview(args.years, args.daily_efc, args.storage_soc, args.storage_temperature_c, args.active_temperature_c, args.c_rate)
    if not rows:
        raise ValueError("Preview duration must be at least half a day")
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out/"aging_daily.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0]); writer.writeheader(); writer.writerows(rows)
    summary = {"kind": "frozen_profile_aging_only_preview", "source_model": m.reference["model_id"],
               "conditions": {k: v for k, v in vars(args).items() if k != "out"},
               "final": rows[-1], "bms_soh_estimate": None,
               "limitations": ["Fixed daily profile; 2RC electrical/thermal feedback is not recomputed as capacity/resistance change.",
                               "BMS observer is not run; capacity retention here is private model truth, not BMS SOH.",
                               "Kokam surrogate transferred to ID.3; no E78 lifetime calibration.",
                               "Long extrapolation and phase-DOD approximations require validation; not a measured lifetime prediction."],
               "extrapolation_flags": sorted(m.extrapolation_flags)}
    (args.out/"summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    (args.out/"aging_model_state.json").write_text(json.dumps(m.state_dict(), ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
