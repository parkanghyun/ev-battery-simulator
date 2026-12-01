import copy
import csv
import json
from pathlib import Path
import tempfile
import threading
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from http.server import ThreadingHTTPServer

from evsim.config import ConfigError, ROOT, read_config, validate_config
from evsim.vehicle import Counters, DriveProfile, drive_demand
from evsim.web_config import from_web
from evsim.simulator import run_simulation
from evsim.export import BASE_SIGNALS, export_run
from control_panel import App, make_handler


class ConfigurationAndPhysicsTests(unittest.TestCase):
    def setUp(self):
        self.c = read_config(ROOT / "configs/default.json")

    def test_topology_and_value_checks(self):
        for section, key, bad in [
            ("battery", "modules", 5), ("battery", "parallel_cells", 0),
            ("battery", "series_groups", True), ("battery", "initial_soc_pct", float("nan")),
            ("vehicle", "drivetrain_efficiency", 1.5),
            ("sensors", "enabled", "false"),
        ]:
            c = copy.deepcopy(self.c)
            c[section][key] = bad
            with self.subTest(key=key), self.assertRaises(ConfigError):
                validate_config(c)

    def test_drive_profiles_fit_duration_and_end_at_rest(self):
        profile = DriveProfile("profiles/city.csv")
        self.assertEqual(profile.at(0, 300)[0], 0)
        self.assertEqual(profile.at(300, 300)[0], 0)
        self.assertGreater(profile.at(60, 300)[0], 0)

    def test_bad_profile_times_are_rejected(self):
        with tempfile.TemporaryDirectory(dir=ROOT / ".tmp") as tmp:
            path = Path(tmp) / "bad.csv"
            path.write_text("time_s,speed_kph,grade_pct\n0,0,0\n0,30,0\n20,0,0\n", encoding="utf-8")
            with self.assertRaises(ConfigError):
                DriveProfile(path)

    def test_acceleration_requires_more_power_and_braking_recovers(self):
        v = self.c["vehicle"]
        constant = drive_demand(v, 50, 50, 0, 10)
        accel = drive_demand(v, 40, 60, 0, 10)
        brake = drive_demand(v, 60, 20, 0, 10)
        self.assertGreater(accel["requested_battery_power_w"], constant["requested_battery_power_w"])
        self.assertLess(brake["requested_battery_power_w"], 0)

    def test_charge_discharge_counters_have_correct_units(self):
        counters = Counters(100)
        counters.advance(10, 360, 3600, 50)
        counters.advance(-5, 400, 3600, 0)
        self.assertEqual(counters.discharge_ah, 10)
        self.assertEqual(counters.charge_ah, 5)
        self.assertEqual(counters.discharge_kwh, 3.6)
        self.assertEqual(counters.charge_kwh, 2)
        self.assertEqual(counters.odometer_km, 150)

    def test_web_conditions_map_to_valid_scenarios(self):
        payload = {"drive_profile": "highway", "drive_seconds": 60, "rest_seconds": 0,
                   "charge_seconds": 30, "charger_type": "DC", "charge_kw": 50,
                   "ambient_c": 35, "initial_soc_pct": 60, "sample_period_s": 10,
                   "seed": 2, "sensor_noise": True}
        config = from_web(payload)
        self.assertEqual(len(config["phases"]), 2)
        self.assertEqual(config["battery"]["initial_temperature_c"], 35)
        self.assertTrue(config["sensors"]["enabled"])
        with self.assertRaises(ConfigError):
            from_web({**payload, "arbitrary_path": "../private"})


class RealPyBaMMIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = read_config(ROOT / "configs/default.json")
        cls.config["battery"]["modules"] = 2
        cls.config["phases"] = [
            {"name": "drive", "mode": "drive", "duration_s": 60,
             "profile_csv": "profiles/city.csv", "ambient_temperature_c": 25},
            {"name": "park", "mode": "rest", "duration_s": 20, "ambient_temperature_c": 25},
            {"name": "ac", "mode": "charge", "duration_s": 30, "charger_type": "AC",
             "charger_power_kw": 7.2, "charger_efficiency": 0.93, "ambient_temperature_c": 25},
            {"name": "dc", "mode": "charge", "duration_s": 30, "charger_type": "DC",
             "charger_power_kw": 50, "charger_efficiency": 0.96, "ambient_temperature_c": 25},
        ]
        cls.result = run_simulation(cls.config, progress=lambda _: None)
        cls.rows = cls.result["observations"]
        cls.tmp = tempfile.TemporaryDirectory(dir=ROOT / ".tmp")
        cls.output = Path(cls.tmp.name) / "export"
        export_run(cls.result, cls.output)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_real_solver_completes_all_phases(self):
        self.assertEqual(self.result["status"], "completed")
        self.assertEqual(len(self.rows), 15)
        self.assertEqual(self.rows[-1]["timestamp_s"], 140)

    def test_every_photo_category_and_signal_dictionary_is_exported(self):
        self.assertTrue(set(BASE_SIGNALS).issubset(self.rows[0]))
        for i in range(1, 97):
            self.assertIn(f"cell_{i:03d}_voltage_v", self.rows[0])
        for i in range(1, 3):
            self.assertIn(f"module_{i:02d}_temperature_c", self.rows[0])
        with (self.output / "team_data/signal_dictionary.csv").open(encoding="utf-8-sig") as handle:
            dictionary = list(csv.DictReader(handle))
        self.assertEqual({r["column"] for r in dictionary}, set(self.rows[0]))

    def test_cell_extremes_and_ids_match_the_same_observations(self):
        for row in self.rows:
            voltages = [row[f"cell_{i:03d}_voltage_v"] for i in range(1, 97)]
            self.assertEqual(row["cell_voltage_max_v"], max(voltages))
            self.assertEqual(row["cell_voltage_min_v"], min(voltages))
            self.assertEqual(voltages[row["cell_voltage_max_id"]-1], max(voltages))
            self.assertEqual(voltages[row["cell_voltage_min_id"]-1], min(voltages))

    def test_pack_voltage_accounts_for_series_sum_and_bus_loss(self):
        for row in self.rows:
            total = sum(row[f"cell_{i:03d}_voltage_v"] for i in range(1, 97))
            self.assertAlmostEqual(row["pack_voltage_v"],
                                   total-row["pack_current_a"]*0.01, places=8)

    def test_module_temperature_extremes_are_consistent(self):
        for row in self.rows:
            temps = [row[f"module_{i:02d}_temperature_c"] for i in (1, 2)]
            self.assertEqual(max(temps), row["battery_temp_max_c"])
            self.assertEqual(min(temps), row["battery_temp_min_c"])

    def test_current_soc_and_ah_are_consistent(self):
        for previous, row in zip(self.rows, self.rows[1:]):
            dt = row["timestamp_s"]-previous["timestamp_s"]
            ah = row["pack_current_a"]*dt/3600
            self.assertAlmostEqual(row["soc_bms_pct"]-previous["soc_bms_pct"], -100*ah/200, places=8)
            delta_discharge = row["cumulative_discharge_ah"]-previous["cumulative_discharge_ah"]
            delta_charge = row["cumulative_charge_ah"]-previous["cumulative_charge_ah"]
            self.assertAlmostEqual(delta_discharge-delta_charge, ah, places=8)

    def test_ac_dc_and_regeneration_are_distinguished(self):
        ac = [r for r in self.rows if r["phase"] == "ac"]
        dc = [r for r in self.rows if r["phase"] == "dc"]
        self.assertTrue(all(r["is_charging"] and r["charge_category"] == "slow_ac" for r in ac))
        self.assertTrue(all(r["is_charging"] and r["charge_category"] == "fast_dc" for r in dc))
        self.assertGreater(abs(dc[-1]["pack_current_a"]), abs(ac[-1]["pack_current_a"]))
        self.assertTrue(any(r["is_regenerating"] and not r["charger_connected"] for r in self.rows))

    def test_soh_estimator_is_explicitly_held_not_fabricated(self):
        self.assertEqual({r["soh_bms_pct"] for r in self.rows}, {100})
        self.assertTrue(all(r["sei_capacity_loss_ah"] >= 0 for r in self.result["private_truth"]))

    def test_all_cumulative_channels_are_monotone(self):
        for key in ("cumulative_charge_ah", "cumulative_discharge_ah",
                    "cumulative_charge_kwh", "cumulative_discharge_kwh", "odometer_km"):
            with self.subTest(key=key):
                self.assertEqual([r[key] for r in self.rows], sorted(r[key] for r in self.rows))

    def test_public_and_private_outputs_are_separated(self):
        public = self.output / "team_data"
        self.assertTrue((public / "obd_timeseries.csv").read_bytes().startswith(b"\xef\xbb\xbf"))
        self.assertFalse((public / "plant_states.csv").exists())
        self.assertTrue((self.output / "private/plant_states.csv").is_file())
        text = (public / "obd_timeseries.csv").read_text(encoding="utf-8-sig")
        self.assertNotIn("sei_capacity_loss_ah", text)
        metadata = json.loads((public / "metadata.json").read_text(encoding="utf-8"))
        self.assertEqual(metadata["pybamm_version"], "26.10.1.1")
        self.assertEqual(metadata["independent_pybamm_models"], 2)

    def test_cell_current_is_not_pack_current(self):
        with (self.output / "team_data/cell_vit.csv").open(encoding="utf-8-sig") as handle:
            vit = list(csv.DictReader(handle))
        self.assertEqual(len(vit), len(self.rows)*2)
        for i, row in enumerate(self.rows):
            self.assertAlmostEqual(float(vit[i*2]["current_a"]), row["pack_current_a"]/40)
        self.assertEqual({r["origin_pack_id"] for r in vit}, {"virtual_pack_seed_42"})

    def test_csv_files_are_finite_and_complete(self):
        with (self.output / "team_data/obd_timeseries.csv").open(encoding="utf-8-sig") as handle:
            csv_rows = list(csv.DictReader(handle))
        self.assertEqual(len(csv_rows), len(self.rows))
        self.assertTrue(all(None not in row and all(v != "" for v in row.values()) for row in csv_rows))

    def test_report_has_public_downloads_and_no_private_links(self):
        html = (self.output / "report.html").read_text(encoding="utf-8")
        self.assertIn('href="team_data/obd_timeseries.csv"', html)
        self.assertNotIn('href="private/', html)

    def test_charge_target_curtails_current_while_remaining_connected(self):
        config = copy.deepcopy(self.config)
        config["battery"]["modules"] = 1
        config["battery"]["charge_target_soc_pct"] = 50
        config["phases"] = [{"name": "at_target", "mode": "charge", "duration_s": 20,
                             "charger_type": "DC", "charger_power_kw": 50,
                             "charger_efficiency": 0.96, "ambient_temperature_c": 25}]
        result = run_simulation(config, progress=lambda _: None)
        self.assertEqual(result["status"], "completed")
        for row in result["observations"][1:]:
            self.assertEqual(row["charger_connected"], 1)
            self.assertEqual(row["is_charging"], 0)
            self.assertEqual(row["power_limited"], 1)
            self.assertAlmostEqual(row["pack_current_a"], 0)

    def test_infeasible_trace_stops_without_fabricated_future_rows(self):
        config = copy.deepcopy(self.config)
        config["battery"]["modules"] = 1
        config["battery"]["pack_max_discharge_a"] = 1
        config["phases"] = [config["phases"][0]]
        result = run_simulation(config, progress=lambda _: None)
        self.assertEqual(result["status"], "stopped_at_limit")
        self.assertIn("infeasible", result["stop_reason"])
        self.assertEqual(result["duration_s"], 0)
        self.assertEqual(len(result["observations"]), 1)


class LocalHTTPTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = App()
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(cls.app))
        cls.url = f"http://127.0.0.1:{cls.server.server_port}"
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=5)

    def test_control_page_is_available(self):
        with urlopen(self.url) as response:
            html = response.read().decode("utf-8")
        self.assertIn(self.app.token, html)
        self.assertIn("PyBaMM", html)

    def test_post_without_token_is_denied(self):
        req = Request(self.url+"/api/run", data=b"{}", headers={"Content-Type": "application/json"})
        with self.assertRaises(HTTPError) as error:
            urlopen(req)
        self.assertEqual(error.exception.code, 403)

    def test_private_paths_cannot_be_downloaded(self):
        for path in ("/runs/nope/private/plant_states.csv", "/runs/../../configs/default.json"):
            with self.subTest(path=path), self.assertRaises(HTTPError) as error:
                urlopen(self.url+path)
            self.assertEqual(error.exception.code, 404)


if __name__ == "__main__":
    unittest.main()
