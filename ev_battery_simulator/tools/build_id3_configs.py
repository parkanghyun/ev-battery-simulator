"""Materialize small, editable presets and input-only field drive traces."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import json
import pandas as pd
from evsim.config import ROOT,read_config
from tools.calibrate_id3 import save_json


def main():
    c=read_config(ROOT/"configs/default.json")
    v=json.loads((ROOT/"calibration/id3_vehicle.json").read_text())
    bms=json.loads((ROOT/"calibration/id3_bms.json").read_text())
    c["scenario_id"]="id3_calibrated_mixed"
    c["sample_period_s"]=5
    c["battery"].update(model="Thevenin",parameter_set="TUM_ID3_78Ah",
        series_groups=108,parallel_cells=2,modules=9,enable_sei=False,
        initial_soc_spread_pct=0,initial_temperature_spread_c=0,
        bus_resistance_ohm=bms["bus_resistance_ohm"],
        pack_max_discharge_a=420,pack_max_charge_a=300,voltage_guard_low_v=2.7,
        voltage_guard_high_v=4.18)
    for key in ["mass_kg","drivetrain_efficiency","regen_efficiency","max_regen_kw",
                "road_load_f0_n","road_load_f1_n_per_kph","road_load_f2_n_per_kph2","auxiliary_offset_w"]:
        c["vehicle"][key]=v[key]
    c["vehicle"]["auxiliary_power_w"]=v["auxiliary_default_w"]
    save_json(ROOT/"configs/id3_calibrated.json",c)
    index=json.loads((ROOT/"datasets/tum_uds/prepared/trip_index.json").read_text())
    # One untouched later trip is bundled as a convenient visible replay preset.
    trip=next(t for t in index["trips"] if t["split"]=="holdout")
    d=pd.read_csv(ROOT/trip["file"])
    profile=pd.DataFrame(dict(time_s=d.timestamp_s,speed_kph=d.speed_kph,grade_pct=0,
        ambient_temperature_c=d.ambient_temperature_c,auxiliary_power_w=d.auxiliary_power_w))
    profile.to_csv(ROOT/"profiles/id1_real.csv",index=False)
    save_json(ROOT/"profiles/id1_real.source.json",dict(**trip,
        source="TUM electric-vehicle-uds-dataset ID1",
        grade="unavailable; assumed flat",auxiliary_missing_fraction=float(d.auxiliary_power_missing.mean()),
        inputs_only=True,time_scaled=False))
    c["scenario_id"]="id1_holdout_2340_replay"
    c["battery"]["initial_soc_pct"]=float(d.measured_soc_pct.iloc[0])
    initial_t=d.measured_temp_max_c.iloc[0]
    if not pd.notna(initial_t) or not -5<=initial_t<=45:
        initial_t=d.ambient_temperature_c.iloc[0]
    c["battery"]["initial_temperature_c"]=float(initial_t)
    c["phases"]=[dict(name="id1_real_drive",mode="drive",duration_s=trip["duration_s"],
        profile_csv="profiles/id1_real.csv",profile_time_mode="original",
        ambient_temperature_c=float(d.ambient_temperature_c.iloc[0]))]
    save_json(ROOT/"configs/id1_replay.json",c)
    print("Wrote calibrated ID.3 and original-time ID1 replay configs.",flush=True)


if __name__=="__main__":
    main()
