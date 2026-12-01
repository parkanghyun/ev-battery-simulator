"""Actual five-pack isolation, raw-six publication and one-vehicle continuation."""
import os
os.environ.setdefault("PYBAMM_DISABLE_TELEMETRY", "true")

import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import zipfile

from evsim.fleet import default_fleet
from evsim.history import HistoryStore
from run_fleet import run_fleet


class FleetPhysicalIntegrationTests(unittest.TestCase):
    def test_five_real_packs_and_single_vehicle_resume_are_independent(self):
        with TemporaryDirectory(dir=Path(__file__).resolve().parent,prefix=".fleet_physical_") as folder:
            root = Path(folder); db = root/"batteries.sqlite3"
            spec = default_fleet()
            spec["fleet_name"] = "five-pack integration"
            for index, vehicle in enumerate(spec["vehicles"],1):
                vehicle["request"].update(battery_id=f"physical_fleet_{index}", driving_mode="general",
                    distance_km=.05, speed_kph=20, temperature_c=20+index*2,
                    initial_soc_pct=60,upper_soc_pct=60,park_time=0,post_charge_rest_minutes=0,
                    hard_acceleration_count=0,hard_braking_count=0,charge_kw=7+index,
                    charger_type="AC",cycle_count=1)
            first = run_fleet(spec,root/"first",progress=lambda *_:None,history_db=db)
            self.assertEqual(first["completed_vehicles"],5)
            store = HistoryStore(db)
            before = {v["request"]["battery_id"]:store.get_battery(v["request"]["battery_id"])
                      for v in spec["vehicles"]}
            self.assertEqual(len(store.list_batteries()),5)
            for vehicle, record in zip(spec["vehicles"],first["vehicles"]):
                target = root/"first"/"vehicles"/vehicle["vehicle_id"]/"team_data"
                with (target/"raw_input.csv").open(encoding="utf-8-sig") as handle:
                    reader = csv.DictReader(handle)
                    self.assertEqual(reader.fieldnames,["vehicle_id","cycle_id","timestamp_s","voltage_v","current_a","temperature_c"])
                    rows = list(reader)
                self.assertEqual({r["vehicle_id"] for r in rows},{vehicle["vehicle_id"]})
                self.assertEqual([path.name for path in target.glob("*.csv")],["raw_input.csv"])
                diagnostics=target.parent/"private/diagnostics"
                with (diagnostics/"obd_timeseries.csv").open(encoding="utf-8-sig") as handle:
                    reader=csv.DictReader(handle)
                    self.assertEqual(len(reader.fieldnames),154)
                    details=list(reader)
                self.assertEqual(len(details),len(rows))
                self.assertEqual({r["battery_id"] for r in details},{vehicle["request"]["battery_id"]})
                self.assertEqual(float(details[0]["interval_s"]),0)
                self.assertEqual([r["timestamp_s"] for r in rows],[r["timestamp_s"] for r in details])
                self.assertEqual([r["voltage_v"] for r in rows],[r["pack_voltage_v"] for r in details])
                self.assertEqual([r["current_a"] for r in rows],[r["pack_current_a"] for r in details])
                for public,detail in zip(rows,details):
                    self.assertAlmostEqual(float(public["temperature_c"]),
                                           float(detail["module_01_temperature_c"]),places=9)
                self.assertGreater(record["charge_ah"],0)
                self.assertGreater(record["discharge_ah"],0)
                self.assertLessEqual(abs(record["final_soc_bms_pct"]-60),.05)
                with (diagnostics/"cell_vit.csv").open(encoding="utf-8-sig") as handle:
                    cells = list(csv.DictReader(handle))
                self.assertEqual(len(cells),len(rows)*216)
                contract = json.loads((target/"model_contract.json").read_text(encoding="utf-8"))
                self.assertFalse(contract["rul_label"]["available"])
            for index,vehicle in enumerate(spec["vehicles"]): vehicle["enabled"] = index == 0
            second = run_fleet(spec,root/"next",progress=lambda *_:None,history_db=db)
            self.assertEqual(second["completed_vehicles"],1)
            for index, vehicle in enumerate(spec["vehicles"]):
                key = vehicle["request"]["battery_id"]
                after = store.get_battery(key)
                if index:
                    self.assertEqual(after,before[key])
                else:
                    self.assertGreater(after["revision"],before[key]["revision"])
                    self.assertEqual(after["snapshot"]["completed_cycles"],2)
                    self.assertEqual(after["origin_pack_id"],before[key]["origin_pack_id"])
                    with (root/"next"/"vehicles"/vehicle["vehicle_id"]/"team_data/raw_input.csv").open(
                            encoding="utf-8-sig") as handle:
                        initial = next(csv.DictReader(handle))
                    self.assertGreater(float(initial["timestamp_s"]),0)
                    self.assertEqual(initial["cycle_id"],"2")
            with zipfile.ZipFile(root/"first"/"team_data/fleet_csv.zip") as archive:
                self.assertFalse(any("/private/" in name for name in archive.namelist()))
                self.assertEqual(len([name for name in archive.namelist() if name.startswith("vehicles/") and name.endswith("/raw_input.csv")]),5)
                self.assertIn("team_data/raw_input.csv",archive.namelist())
                self.assertFalse(any(name.endswith(".csv") and not name.endswith("/raw_input.csv") for name in archive.namelist()))


if __name__ == "__main__":
    unittest.main()
