"""Actual resumed driving checks absolute clocks, cumulative counters and exports."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from evsim.web_config import from_web
from evsim.simulator import run_simulation
from evsim.export import export_run
from evsim.history import HistoryError
from evsim.impact import battery_impact


class LifetimeIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=TemporaryDirectory(dir=Path(__file__).resolve().parent,prefix=".life_integrated_")
        cls.base=Path(cls.temp.name)
        cls.db=cls.base/"history.sqlite3"
        p=dict(interface_version=3,driving_mode="general",distance_km=1,speed_kph=40,
            park_time=1,park_unit="minutes",temperature_c=25,initial_soc_pct=60,
            hard_acceleration_count=1,hard_braking_count=1,seed=42,
            lifetime_enabled=True,battery_id="integration",repeat_days=1,
            charge_minutes=0,charge_kw=7,charger_type="AC")
        cls.config=from_web(p)
        cls.config["phases"]=cls.config["phases"][:2]
        cls.first=run_simulation(cls.config,lambda *_:None,history_db=cls.db)
        cls.config["battery"]["initial_soc_pct"]=90
        cls.second=run_simulation(cls.config,lambda *_:None,history_db=cls.db)
        cls.output=export_run(cls.second,cls.base/"result")

    @classmethod
    def tearDownClass(cls):
        assert cls.base.resolve().is_relative_to(Path(__file__).resolve().parent)
        cls.temp.cleanup()

    def test_same_battery_continues_state_and_observed_counters(self):
        a,b=self.first["observations"][-1],self.second["observations"][0]
        self.assertAlmostEqual(a["timestamp_s"],b["timestamp_s"])
        self.assertAlmostEqual(a["soc_bms_pct"],b["soc_bms_pct"],places=8)
        for key in ("cumulative_charge_ah","cumulative_discharge_ah",
                    "cumulative_charge_kwh","cumulative_discharge_kwh","odometer_km"):
            self.assertAlmostEqual(a[key],b[key],places=9)
        self.assertEqual(a["origin_pack_id"],b["origin_pack_id"])
        self.assertAlmostEqual(self.second["observations"][-1]["odometer_km"],2,places=7)
        self.assertEqual(self.second["lifetime"]["session_count"],2)

    def test_absolute_event_clock_matches_cell_samples_and_session_energy(self):
        result=self.second
        times={row["timestamp_s"] for row in result["observations"]}
        self.assertTrue(all(event["timestamp_s"] in times for event in result["drive_events"]))
        impact=battery_impact(result)
        first=result["observations"][0]
        last=[row for row in result["observations"] if row["mode"]=="drive"][-1]
        expected=(last["cumulative_discharge_kwh"]-first["cumulative_discharge_kwh"]
                  -last["cumulative_charge_kwh"]+first["cumulative_charge_kwh"])
        self.assertAlmostEqual(impact["net_energy_kwh"],expected)

    def test_public_contract_has_estimator_status_and_censored_rul(self):
        team=self.output/"team_data"
        contract=json.loads((team/"model_contract.json").read_text(encoding="utf-8"))
        self.assertFalse(contract["rul_label"]["available"])
        self.assertTrue(contract["rul_label"]["right_censored"])
        with (team/"obd_timeseries.csv").open(encoding="utf-8-sig") as f:
            columns=next(csv.reader(f))
        self.assertEqual(len(columns),149)
        self.assertFalse(any("true" in name or "rul" in name for name in columns))
        self.assertTrue((team/"soh_estimation.csv").is_file())
        self.assertTrue((team/"lifetime_history.csv").is_file())
        self.assertTrue((self.output/"private/final_checkpoint.json").is_file())

    def test_changed_pack_seed_cannot_overwrite_existing_battery(self):
        import copy
        config=copy.deepcopy(self.config)
        config["seed"]+=1
        config["phases"]=[dict(name="compatibility_probe",mode="rest",duration_s=1,
                              ambient_temperature_c=25,park_power_w=24.1667)]
        with self.assertRaises(HistoryError):
            run_simulation(config,lambda *_:None,history_db=self.db)


if __name__=="__main__":
    unittest.main()
