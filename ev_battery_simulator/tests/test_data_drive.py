"""Independent distance/event audits and real PyBaMM integration for data modes."""
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
import pandas as pd

from evsim.config import ROOT,ConfigError,read_config
from evsim.data_drive import DataDriveProfile,HardEventCounter,catalog
from evsim.export import export_run
from evsim.simulator import run_simulation
from evsim.web_config import from_web,preview


def spec(mode="general",distance=10,speed=60,acceleration=3,braking=4):
    return dict(mode=mode,distance_km=distance,max_speed_kph=speed,
        hard_acceleration_count=acceleration,hard_braking_count=braking)


def audit_profile(profile):
    data=np.asarray(profile.rows,dtype=float)
    dt=np.diff(data[:,0])
    acceleration=np.diff(data[:,1])/3.6/dt
    def episodes(mask):
        return int(np.count_nonzero(mask & ~np.r_[False,mask[:-1]]))
    return dict(distance=float(np.sum((data[:-1,1]+data[1:,1])/2*dt/3600)),
        counts=dict(hard_acceleration=episodes(acceleration>=1.5-1e-7),
                    hard_braking=episodes(acceleration<=-1.3+1e-7)),
        data=data,dt=dt,acceleration=acceleration)


def web_payload(mode="general",distance=10,speed=60,acceleration=3,braking=4):
    return dict(interface_version=3,driving_mode=mode,distance_km=distance,speed_kph=speed,
        park_time=0,park_unit="minutes",temperature_c=25,
        hard_acceleration_count=acceleration,hard_braking_count=braking,seed=42)


class DatasetDrivingProfileTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.vehicle=read_config(ROOT/"configs/id3_calibrated.json")["vehicle"]

    def test_distance_and_independent_event_counts_in_every_mode(self):
        for mode,speed in [("urban",60),("highway",100),("general",60)]:
            for a,b in [(0,0),(3,4),(4,0),(0,3)]:
                with self.subTest(mode=mode,acceleration=a,braking=b):
                    route=DataDriveProfile(spec(mode=mode,speed=speed,acceleration=a,braking=b),self.vehicle)
                    audit=audit_profile(route)
                    self.assertAlmostEqual(audit["distance"],10,places=8)
                    self.assertTrue(np.all(audit["dt"]>0))
                    self.assertEqual(audit["data"][0,1],0)
                    self.assertEqual(audit["data"][-1,1],0)
                    self.assertLessEqual(audit["data"][:,1].max(),speed+1e-8)
                    expected=dict(hard_acceleration=a,hard_braking=b)
                    self.assertEqual(audit["counts"],expected)
                    self.assertEqual(route.event_summary["requested"],expected)
                    self.assertEqual(route.event_summary["planned"],expected)
                    self.assertEqual(len(route.schedule),a+b)

    def test_data_modes_have_variation_and_urban_has_actual_interior_stops(self):
        urban=DataDriveProfile(spec("urban",acceleration=0,braking=0),self.vehicle)
        highway=DataDriveProfile(spec("highway",speed=100,acceleration=0,braking=0),self.vehicle)
        general=DataDriveProfile(spec(acceleration=0,braking=0),self.vehicle)
        for route in [urban,highway,general]:
            data=np.asarray(route.rows)
            holds=(np.diff(data[:,0])>1.01)&(abs(np.diff(data[:,1]))<1e-9)
            held_speeds=np.unique(np.round(data[1:,1][holds & (data[1:,1]>0)],3))
            self.assertGreaterEqual(len(held_speeds),2)
        urb=np.asarray(urban.rows)
        # A stopped plateau after movement and before later movement is a real internal stop.
        interior=[]
        for a,b in zip(urb,urb[1:]):
            if a[1]==b[1]==0 and b[0]-a[0]>1:
                before=urb[urb[:,0]<a[0],1]
                after=urb[urb[:,0]>b[0],1]
                if np.any(before>0) and np.any(after>0):
                    interior.append((a[0],b[0]))
        self.assertTrue(interior)
        high=np.asarray(highway.rows)
        self.assertTrue(np.all(high[1:-1,1]>0))

    def test_seed_reproduces_rows_and_provenance_is_train_only(self):
        a=DataDriveProfile(spec(),self.vehicle,42)
        b=DataDriveProfile(spec(),self.vehicle,42)
        self.assertEqual(a.rows,b.rows)
        self.assertEqual(a.metadata,b.metadata)
        source_lookup={p["id"]:p for mode in catalog()["profiles"].values() for p in mode}
        self.assertTrue(a.metadata["source_templates"])
        for source in a.metadata["source_templates"]:
            self.assertEqual(source["source_split"],"train")
            raw=source_lookup[source["id"]]
            self.assertEqual(source["source_file"],raw["source_file"])
            self.assertEqual(source["source_start_s"],raw["source_start_s"])
            self.assertEqual(source["source_end_s"],raw["source_end_s"])
            self.assertTrue((ROOT/source["source_file"]).is_file())
            if source["id"].startswith("reference_highway"):
                self.assertLessEqual(source["source_end_s"],6161)

    def test_counts_must_be_integer_and_feasible_for_requested_distance(self):
        for field in ["hard_acceleration_count","hard_braking_count"]:
            for invalid in [True,False,3.0,2.5,-1,101]:
                s=spec();s[field]=invalid
                with self.subTest(field=field,value=invalid),self.assertRaises(ConfigError):
                    DataDriveProfile(s,self.vehicle)
        with self.assertRaises(ConfigError):
            DataDriveProfile(spec(distance=.05,speed=100,acceleration=3,braking=4),self.vehicle)

    def test_counter_counts_episodes_not_samples(self):
        counter=HardEventCounter()
        values=[0,2,2,2,0,2,0,-2,-2,-2,0]
        outputs=[counter.observe(value) for value in values]
        self.assertEqual(counter.counts,dict(hard_acceleration=2,hard_braking=1))
        self.assertEqual(outputs[1],outputs[2])
        self.assertEqual(outputs[7],outputs[8])

    def test_web_v3_maps_counts_without_old_single_event_checkbox(self):
        p=web_payload()
        c=from_web(p)
        self.assertEqual(c["phases"][0]["data_drive"],spec())
        summary=preview(p)
        self.assertEqual(summary["driving_mode"],"general")
        self.assertEqual(summary["driving_event_summary"]["planned"],
                         dict(hard_acceleration=3,hard_braking=4))


class DataDrivePyBaMMTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c=from_web(web_payload())
        cls.c["battery"]["modules"]=1
        cls.result=run_simulation(cls.c,progress=lambda *_:None)

    def test_actual_solver_runs_ten_km_and_completes_requested_three_four(self):
        r=self.result
        self.assertEqual(r["status"],"completed")
        summary=r["driving_event_summary"]
        self.assertTrue(summary["complete"])
        self.assertEqual(summary["requested"],dict(hard_acceleration=3,hard_braking=4))
        self.assertEqual(summary["actual"],summary["requested"])
        self.assertAlmostEqual(r["observations"][-1]["odometer_km"]-
                               r["observations"][0]["odometer_km"],10,places=8)
        self.assertTrue(all(np.isfinite(row["pack_voltage_v"]) and
                            np.isfinite(row["pack_current_a"]) for row in r["observations"]))

    def test_event_csv_unique_ids_match_actual_not_sample_count(self):
        with tempfile.TemporaryDirectory(dir=ROOT/".tmp") as tmp:
            output=export_run(self.result,Path(tmp)/"result")
            events=pd.read_csv(output/"team_data/drive_events.csv")
            for kind,expected in self.result["driving_event_summary"]["actual"].items():
                ids=events.loc[events.hard_event_type==kind,"hard_event_id"]
                self.assertEqual(ids.nunique(),expected)
                self.assertEqual(set(ids),set(range(1,expected+1)))
                self.assertGreater(len(ids),expected)
            manifest=json.loads((output/"team_data/metadata.json").read_text())
            self.assertEqual(manifest["driving_event_summary"]["actual"],
                             dict(hard_acceleration=3,hard_braking=4))
            self.assertTrue((output/"team_data/driving_provenance.json").is_file())

    def test_early_stop_does_not_claim_unexecuted_events_or_completion(self):
        c=from_web(web_payload())
        c["battery"]["modules"]=1
        c["battery"]["pack_max_discharge_a"]=1
        result=run_simulation(c,progress=lambda *_:None)
        self.assertEqual(result["status"],"stopped_at_limit")
        summary=result["driving_event_summary"]
        self.assertFalse(summary["complete"])
        self.assertNotEqual(summary["actual"],summary["requested"])
        for kind in ["hard_acceleration","hard_braking"]:
            self.assertLessEqual(summary["actual"][kind],summary["requested"][kind])
        self.assertLess(result["duration_s"],result["requested_duration_s"])

    def test_nine_module_data_drive_preserves_149_column_obd_contract(self):
        c=from_web(web_payload(distance=2,speed=40,acceleration=1,braking=1))
        result=run_simulation(c,progress=lambda *_:None)
        self.assertEqual(result["status"],"completed")
        with tempfile.TemporaryDirectory(dir=ROOT/".tmp") as tmp:
            output=export_run(result,Path(tmp)/"result")
            obd=pd.read_csv(output/"team_data/obd_timeseries.csv")
            self.assertEqual(obd.shape[1],149)
            self.assertTrue({"pack_voltage_v","pack_current_a","soc_bms_pct","battery_temp_max_c",
                             "cell_108_voltage_v","module_09_temperature_c"}<=set(obd))
            events=pd.read_csv(output/"team_data/drive_events.csv")
            for kind in ["hard_acceleration","hard_braking"]:
                self.assertEqual(events.loc[events.hard_event_type==kind,"hard_event_id"].nunique(),1)


if __name__=="__main__":
    unittest.main()
