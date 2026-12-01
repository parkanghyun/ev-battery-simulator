import copy
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
import pandas as pd
from evsim.config import ROOT,ConfigError,read_config,validate_config
from evsim.field_data import causal_align
from evsim.id3 import bms_data
from evsim.simulator import run_simulation
from evsim.export import export_run
from evsim.vehicle import DriveProfile


class DataBoundaryTests(unittest.TestCase):
    def test_alignment_never_uses_future_or_crosses_long_gap(self):
        s=pd.Series([10.,20.],index=pd.to_datetime(["2023-01-01 00:00:05","2023-01-01 00:01:00"]))
        t=pd.to_datetime(["2023-01-01 00:00:00","2023-01-01 00:00:06","2023-01-01 00:00:20"])
        result=causal_align(s,t,3)
        self.assertTrue(np.isnan(result.iloc[0]))
        self.assertEqual(result.iloc[1],10)
        self.assertTrue(np.isnan(result.iloc[2]))

    def test_replay_has_original_timing_and_no_measured_targets(self):
        d=pd.read_csv(ROOT/"profiles/id1_real.csv")
        self.assertEqual(set(d),{"time_s","speed_kph","grade_pct","ambient_temperature_c","auxiliary_power_w"})
        p=DriveProfile("profiles/id1_real.csv",preserve_time=True)
        self.assertEqual(p.at(100,300),p.at(100,1000))
        idx=json.loads((ROOT/"datasets/tum_uds/prepared/trip_index.json").read_text())
        train=[x["start"] for x in idx["trips"] if x["split"]=="train"]
        test=[x["start"] for x in idx["trips"] if x["split"]=="holdout"]
        self.assertLess(max(train),min(test))

    def test_unfitted_aging_option_is_rejected(self):
        c=read_config(ROOT/"configs/id3_calibrated.json")
        c["battery"]["enable_sei"]=True
        with self.assertRaises(ConfigError):
            validate_config(c)


class CalibratedIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c=read_config(ROOT/"configs/id3_calibrated.json")
        cls.c["phases"]=[
            dict(name="drive",mode="drive",duration_s=60,profile_csv="profiles/city.csv",ambient_temperature_c=25),
            dict(name="rest",mode="rest",duration_s=10,ambient_temperature_c=25),
            dict(name="charge",mode="charge",duration_s=20,ambient_temperature_c=25,
                 charger_type="DC",charger_power_kw=80,charger_efficiency=.96)]
        cls.r=run_simulation(cls.c,progress=lambda *_:None)
        cls.rows=cls.r["observations"]

    def test_real_pybamm_pack_exports_all_photo_fields_and_provenance(self):
        self.assertEqual(self.r["status"],"completed")
        self.assertEqual(len(self.rows),19)
        self.assertEqual(len(self.rows[0]),149)
        self.assertEqual(self.r["nominal_cell_capacity_ah"],78)
        self.assertEqual(self.r["nominal_pack_capacity_ah"],156)
        with tempfile.TemporaryDirectory(dir=ROOT/".tmp") as tmp:
            output=export_run(self.r,Path(tmp)/"result")
            meta=json.loads((output/"team_data/metadata.json").read_text())
            self.assertEqual(meta["chemistry"],"ID3_78Ah_NMC_graphite")
            self.assertEqual(len(meta["calibration_sha256"]),5)
            vit=pd.read_csv(output/"team_data/cell_vit.csv")
            np.testing.assert_allclose(vit.current_a.to_numpy().reshape(-1,9)[:,0],
                                       np.array([r["pack_current_a"]/2 for r in self.rows]))

    def test_pack_voltage_sum_and_soc_counter_have_correct_scales(self):
        q=bms_data()["usable_capacity_ah"]
        for a,b in zip(self.rows,self.rows[1:]):
            expected=-100*b["pack_current_a"]*(b["timestamp_s"]-a["timestamp_s"])/3600/q
            self.assertAlmostEqual(b["soc_bms_pct"]-a["soc_bms_pct"],expected,places=8)
            self.assertAlmostEqual(b["pack_voltage_v"],
                sum(b[f"cell_{i:03d}_voltage_v"] for i in range(1,109)),places=7)
        self.assertTrue(any(r["is_regenerating"] for r in self.rows))
        self.assertTrue(any(r["is_charging"] for r in self.rows))
        self.assertTrue(all(t["sei_capacity_loss_ah"]==0 for t in self.r["private_truth"]))

    def test_rest_only_export_preserves_parameter_snapshot(self):
        c=copy.deepcopy(self.c)
        c["battery"]["modules"]=1
        c["phases"]=[dict(name="rest",mode="rest",duration_s=5,ambient_temperature_c=25)]
        result=run_simulation(c,progress=lambda *_:None)
        with tempfile.TemporaryDirectory(dir=ROOT/".tmp") as tmp:
            output=export_run(result,Path(tmp)/"result")
            self.assertTrue((output/"reproducibility/id3_cell.json").is_file())


if __name__=="__main__":
    unittest.main()
