"""Fleet validation, publication boundaries and orchestration regression tests."""
import csv
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch
import zipfile

import control_panel
from evsim.config import ConfigError
from evsim.fleet import MAX_VEHICLES, FleetProfiles, default_fleet, public_fleet_file, validate_fleet
import run_fleet


def registered_fleet(count, selected=()):
    """Small valid conditions, with distinct identities for a large registry."""
    spec = default_fleet()
    template = spec["vehicles"][0]
    spec["vehicles"] = []
    for index in range(count):
        vehicle = deepcopy(template)
        vehicle.update(vehicle_id=f"EV-{index+1:03d}", name=f"차량 {index+1}", enabled=index in selected)
        vehicle["request"].update(battery_id=f"registry_ev_{index+1:03d}", driving_mode="general",
            distance_km=.05, speed_kph=20, hard_acceleration_count=0, hard_braking_count=0)
        spec["vehicles"].append(vehicle)
    return spec


class FleetConfigurationTests(unittest.TestCase):
    def test_defaults_are_five_distinct_saved_batteries_and_conditions(self):
        fleet = default_fleet()
        self.assertEqual(len(fleet["vehicles"]), 5)
        self.assertEqual(len({v["request"]["battery_id"] for v in fleet["vehicles"]}), 5)
        self.assertEqual(len({v["vehicle_id"] for v in fleet["vehicles"]}), 5)
        self.assertGreater(len({v["request"]["charge_kw"] for v in fleet["vehicles"]}), 1)
        self.assertGreater(len({v["request"]["temperature_c"] for v in fleet["vehicles"]}), 1)

    def test_new_store_starts_with_one_vehicle_without_writing_profiles(self):
        with TemporaryDirectory(dir=Path(__file__).resolve().parent, prefix=".fleet_fresh_") as folder:
            store = FleetProfiles(Path(folder)/"profiles.json")
            profiles = store.load()
            self.assertEqual(len(profiles["vehicles"]),1)
            self.assertFalse(store.path.exists())
            self.assertEqual(len(default_fleet()["vehicles"]),5)

    def test_existing_five_vehicle_profiles_are_preserved_on_load(self):
        with TemporaryDirectory(dir=Path(__file__).resolve().parent, prefix=".fleet_existing_") as folder:
            store = FleetProfiles(Path(folder)/"profiles.json")
            original = default_fleet()
            original["vehicles"][4]["name"] = "기존 차량"
            original["vehicles"][4]["request"]["battery_id"] = "already_used_pack"
            store.save(original)
            before = store.path.read_bytes()
            self.assertEqual(store.load(),original)
            self.assertEqual(store.path.read_bytes(),before)

    def test_six_and_one_hundred_registrations_round_trip_with_selection_unchanged(self):
        with TemporaryDirectory(dir=Path(__file__).resolve().parent, prefix=".fleet_large_") as folder:
            store = FleetProfiles(Path(folder)/"profiles.json")
            for count in (6, 100):
                with self.subTest(registered=count):
                    spec = registered_fleet(count, selected=(1, count-1))
                    self.assertEqual(store.save(spec), spec)
                    self.assertEqual(store.load(), spec)
                    self.assertEqual(len(store.load()["vehicles"]), count)
                    self.assertEqual([v["vehicle_id"] for v in store.load()["vehicles"] if v["enabled"]],
                                     ["EV-002", f"EV-{count:03d}"])

    def test_one_hundred_and_first_registration_is_rejected_without_replacing_saved_profiles(self):
        with TemporaryDirectory(dir=Path(__file__).resolve().parent, prefix=".fleet_limit_") as folder:
            store = FleetProfiles(Path(folder)/"profiles.json")
            original = registered_fleet(6, selected=(0,))
            store.save(original)
            before = store.path.read_bytes()
            with self.assertRaisesRegex(ConfigError, f"1~{MAX_VEHICLES}대"):
                store.save(registered_fleet(MAX_VEHICLES+1))
            self.assertEqual(store.path.read_bytes(), before)

    def test_duplicate_battery_or_vehicle_ids_are_rejected_case_insensitively(self):
        for field in ("vehicle_id", "battery_id"):
            fleet = default_fleet()
            if field == "vehicle_id":
                fleet["vehicles"][1][field] = fleet["vehicles"][0][field].lower()
            else:
                fleet["vehicles"][1]["request"][field] = fleet["vehicles"][0]["request"][field].upper()
            with self.subTest(field=field), self.assertRaises(ConfigError):
                validate_fleet(fleet)

    def test_bad_ids_and_unknown_fields_are_rejected(self):
        for identity in ("../other", "a/b", "a\\b", "CON", "nul", "", "a"*65):
            fleet = default_fleet()
            fleet["vehicles"][0]["vehicle_id"] = identity
            with self.subTest(identity=identity), self.assertRaises(ConfigError):
                validate_fleet(fleet)
        fleet = default_fleet(); fleet["extra"] = 1
        with self.assertRaises(ConfigError): validate_fleet(fleet)
        fleet = default_fleet(); fleet["vehicles"][0]["request"]["hidden_truth"] = 80
        with self.assertRaises(ConfigError): validate_fleet(fleet)

    def test_vehicle_limit_boolean_and_persistence_contracts(self):
        for change in ("empty", "enabled", "no_history"):
            fleet = default_fleet()
            if change == "empty": fleet["vehicles"] = []
            if change == "enabled": fleet["vehicles"][0]["enabled"] = 1
            if change == "no_history": fleet["vehicles"][0]["request"]["lifetime_enabled"] = False
            with self.subTest(change=change), self.assertRaises(ConfigError): validate_fleet(fleet)

    def test_atomic_profile_save_preserves_previous_valid_config_on_error(self):
        with TemporaryDirectory(dir=Path(__file__).resolve().parent, prefix=".fleet_profiles_") as folder:
            store = FleetProfiles(Path(folder)/"profiles.json")
            fleet = store.load()
            fleet["vehicles"][0]["request"]["charge_kw"] = 11
            saved = store.save(fleet)
            self.assertEqual(FleetProfiles(store.path).load(), saved)
            invalid = default_fleet(); invalid["vehicles"][1]["request"]["charge_kw"] = 0
            with self.assertRaises(ConfigError): store.save(invalid)
            self.assertEqual(store.load(), saved)
            self.assertEqual(list(Path(folder).glob("*.tmp")), [])
            store.path.write_text("broken", encoding="utf-8")
            with self.assertRaises(ConfigError): store.load()

    def test_public_routes_cannot_publish_private_or_traversal_paths(self):
        for allowed in ("report.html", "team_data/fleet_csv.zip",
                        "team_data/raw_input.csv",
                        "vehicles/EV-001/team_data/raw_input.csv",
                        "vehicles/EV-001/team_data/metadata.json",
                        "vehicles/EV-001/team_data/observation_analysis.json",
                        "vehicles/EV-001/team_data/model_contract.json"):
            with self.subTest(allowed=allowed): self.assertTrue(public_fleet_file(allowed))
        for denied in ("private/aging_truth.json", "vehicles/EV-001/private/final_checkpoint.json",
                       "vehicles/../team_data/obd_timeseries.csv", "vehicles/CON/report.html",
                       "vehicles/EV-001/../../request.json",
                       "vehicles/EV-001/team_data/../private/plant_states.csv",
                       "vehicles/EV-001//team_data/obd_timeseries.csv", "request.json",
                       "team_data/fleet_summary.csv", "vehicles/EV-001/team_data/cell_vit.csv",
                       "vehicles/EV-001/team_data/obd_timeseries.csv",
                       "vehicles/EV-001/team_data/input_readiness.csv"):
            with self.subTest(denied=denied): self.assertFalse(public_fleet_file(denied))

    def test_empty_selection_is_saved_but_cannot_run(self):
        fleet = default_fleet()
        for vehicle in fleet["vehicles"]: vehicle["enabled"] = False
        validate_fleet(fleet)
        with TemporaryDirectory(dir=Path(__file__).resolve().parent, prefix=".fleet_none_") as folder:
            target = Path(folder)/"result"
            with self.assertRaises(ConfigError): run_fleet.run_fleet(fleet, target)
            self.assertFalse(target.exists())

    def test_fleet_dispatch_uses_same_control_process_and_saves_profiles(self):
        with TemporaryDirectory(dir=Path(__file__).resolve().parent, prefix=".fleet_dispatch_") as folder:
            process = Mock(); process.poll.return_value = 0
            with patch.object(control_panel,"ROOT",Path(folder)), patch.object(
                    control_panel.subprocess,"Popen",return_value=process) as launch:
                app = control_panel.App()
                job_id = app.start(default_fleet())
                spec = app.fleet_profiles().load()
                self.assertEqual(Path(launch.call_args.args[0][1]).name, "run_fleet.py")
                self.assertEqual(app.jobs[job_id]["kind"], "fleet")
                self.assertEqual(len(spec["vehicles"]), 5)

    def test_busy_control_does_not_overwrite_fleet_conditions(self):
        with TemporaryDirectory(dir=Path(__file__).resolve().parent, prefix=".fleet_busy_") as folder:
            with patch.object(control_panel,"ROOT",Path(folder)):
                app = control_panel.App()
                original = app.fleet_profiles().save(default_fleet())
                running = Mock(); running.poll.return_value = None
                app.jobs["running"] = {"process":running}
                changed = default_fleet(); changed["fleet_name"] = "changed"
                with self.assertRaises(ConfigError): app.start_fleet(changed)
                self.assertEqual(app.fleet_profiles().load(), original)

    def test_completed_fleet_download_context_survives_server_restart(self):
        with TemporaryDirectory(dir=Path(__file__).resolve().parent, prefix=".fleet_restore_") as folder:
            root = Path(folder); job_id = "20261029_180000_abcdef"
            result = root/"runs"/job_id/"result"; result.mkdir(parents=True)
            (result.parent/"request.json").write_text(json.dumps(default_fleet()), encoding="utf-8")
            manifest = dict(kind="fleet_result",status="completed",vehicles=[],
                            parameter_set="M50T_COMPOSITE_DFN_RESEARCH")
            (result/"manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            with patch.object(control_panel,"ROOT",root):
                fresh_app = control_panel.App()
                self.assertEqual(fresh_app.latest_fleet()["job_id"], job_id)
                self.assertEqual(fresh_app.status(job_id)["summary"], manifest)
                self.assertIsNone(fresh_app.fleet_output("../escape"))


class DummyCycleRunner:
    def __init__(self, fail_battery=None, incomplete_battery=None):
        self.calls = []
        self.counters = {}
        self.fail_battery = fail_battery
        self.incomplete_battery = incomplete_battery

    def __call__(self, config, output, progress, history_db, *, _public_output=True):
        if _public_output is not False:
            raise AssertionError("Fleet must finish identity tagging before public output finalization")
        battery = config["lifetime"]["battery_id"]
        self.calls.append((battery, history_db))
        if battery == self.fail_battery:
            raise RuntimeError("test vehicle failure")
        index = self.counters.get(battery, 0)+1
        self.counters[battery] = index
        team = output/"team_data"; team.mkdir(parents=True)
        (output/"private").mkdir()
        (output/"private"/"final_checkpoint.json").write_text('{"secret":123}', encoding="utf-8")
        (output/"report.html").write_text("vehicle report", encoding="utf-8")
        def write(name, rows):
            with (team/name).open("w", encoding="utf-8-sig", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader(); writer.writerows(rows)
        status = "stopped_at_limit" if battery == self.incomplete_battery else "completed"
        write("obd_timeseries.csv", [
            dict(timestamp_s=20*(index-1), interval_s=0, pack_voltage_v=400,
                 pack_current_a=0, cycle_id=index, cycle_stage="discharge",
                 module_01_temperature_c=25,module_02_temperature_c=27,
                 origin_pack_id="fixture_"+battery),
            dict(timestamp_s=20*index, interval_s=20, pack_voltage_v=399.9,
                 pack_current_a=2, cycle_id=index, cycle_stage="discharge",
                 module_01_temperature_c=25,module_02_temperature_c=27,
                 origin_pack_id="fixture_"+battery)])
        write("cell_vit.csv", [dict(timestamp_s=20*index, cell_id=i, current_a=1) for i in (1,2)])
        write("cycle_summary.csv",[dict(cycle_id=index,status="completed" if status=="completed" else "incomplete",
                                       distance_km=.1,charge_ah=.02,discharge_ah=.03)])
        write("lifetime_history.csv",[dict(battery_id=battery,session_id=index)])
        write("signal_dictionary.csv",[dict(column="timestamp_s",unit="s",description="time")])
        for file in ("model_contract.json","metadata.json"):
            (team/file).write_text('{"rul_label":{"available":false}}', encoding="utf-8")
        manifest = dict(status=status,stop_reason="cold charge" if status != "completed" else "",
            duration_s=20,columns=9,observation_rows=2,
            battery_soc=dict(initial_bms_pct=60,final_bms_pct=59.99),
            cycle_protocol=dict(completed_cycles=int(status=="completed"), total_completed_cycles=index,total_efc=index*.01),
            lifetime=dict(total_age_days=20*index/86400,history_summary=dict(odometer_km=index*.1)),
            soh_estimation=dict(soh_bms_pct=100,soh_estimate_valid=False,
                                soh_estimation_status="waiting_for_rest",soh_last_update_s=None))
        progress("PROGRESS 50% | SOC=59.9%")
        return manifest


class FleetRunnerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory(dir=Path(__file__).resolve().parent,prefix=".fleet_runner_")
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name)

    def run_case(self, spec, runner, name="result"):
        with patch.object(run_fleet,"run_cycles",runner):
            result = run_fleet.run_fleet(spec,self.path/name,progress=lambda *_:None,
                                          history_db=self.path/"history.sqlite3")
        return result,self.path/name

    def diagnostic(self, output, filename):
        matches=list((output/"private/diagnostics").rglob(filename))
        self.assertEqual(len(matches),1,filename)
        return matches[0]

    def raw_rows(self, output):
        path=output/"team_data/raw_input.csv"
        self.assertFalse(path.read_bytes().startswith(b"\xef\xbb\xbf"))
        with path.open(encoding="utf-8",newline="") as handle:
            reader=csv.DictReader(handle)
            self.assertEqual(reader.fieldnames,["vehicle_id","cycle_id","timestamp_s","voltage_v","current_a","temperature_c"])
            return list(reader)

    def test_five_vehicles_are_sequential_and_csv_identities_never_mix(self):
        fake = DummyCycleRunner()
        manifest, output = self.run_case(default_fleet(),fake)
        self.assertEqual(manifest["parameter_set"],"M50T_COMPOSITE_DFN_RESEARCH")
        self.assertEqual(manifest["battery_parameter_sets"],["M50T_COMPOSITE_DFN_RESEARCH"])
        report=(output/"report.html").read_text(encoding="utf-8")
        self.assertIn("M50T 묶음 DFN",report)
        self.assertNotIn("배터리 계산은 E78",report)
        self.assertIn("SOH 추정 미구현",report)
        self.assertEqual(manifest["completed_vehicles"],5)
        self.assertEqual([call[0] for call in fake.calls],
                         [v["request"]["battery_id"] for v in default_fleet()["vehicles"]])
        self.assertEqual(len(set(call[1] for call in fake.calls)),1)
        for row in manifest["vehicles"]:
            vehicle_output=output/"vehicles"/row["vehicle_id"]
            folder = vehicle_output/"team_data"
            values=self.raw_rows(vehicle_output)
            self.assertEqual({v["vehicle_id"] for v in values},{row["vehicle_id"]})
            self.assertNotIn("battery_id",values[0])
            self.assertEqual(float(values[-1]["current_a"]),2)
            self.assertEqual(float(values[-1]["voltage_v"]),399.9)
            self.assertEqual(values[-1]["temperature_c"],"25")
            metadata=json.loads((folder/"metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(metadata["public_export"]["temperature"],"fixed_module_sensor")
            self.assertEqual(metadata["public_export"]["temperature_channel_id"],"module_01_temperature_c")
            self.assertEqual(metadata["acquisition_metadata"]["temperature_channel_id"],"module_01_temperature_c")
            self.assertEqual(row["columns"],6)
            self.assertEqual([p.name for p in folder.glob("*.csv")],["raw_input.csv"])
            with self.diagnostic(vehicle_output,"lifetime_history.csv").open(encoding="utf-8-sig") as handle:
                self.assertEqual(next(csv.reader(handle)).count("battery_id"),1)
            with self.diagnostic(vehicle_output,"obd_timeseries.csv").open(encoding="utf-8-sig") as handle:
                self.assertEqual({v["battery_id"] for v in csv.DictReader(handle)},{row["battery_id"]})
        combined=self.raw_rows(output)
        self.assertEqual(len(combined),10)
        self.assertEqual({v["vehicle_id"] for v in combined},{r["vehicle_id"] for r in manifest["vehicles"]})
        self.assertEqual(manifest["public_export"]["temperature_channel_id"],"module_01_temperature_c")
        self.assertFalse((output/"team_data/fleet_summary.csv").exists())
        self.assertTrue(self.diagnostic(output,"fleet_summary.csv").is_file())
        self.assertTrue((output/"manifest.json").is_file())
        self.assertEqual(json.loads((output/"fleet_progress.json").read_text(encoding="utf-8"))["state"],"finished")

    def test_only_two_selected_vehicles_execute_from_a_larger_registry(self):
        spec = registered_fleet(10, selected=(1, 8))
        before = deepcopy(spec)
        fake = DummyCycleRunner()
        manifest, output = self.run_case(spec, fake)
        self.assertEqual(spec, before)
        self.assertEqual([battery for battery, _ in fake.calls], ["registry_ev_002", "registry_ev_009"])
        self.assertEqual(manifest["requested_vehicles"], 2)
        self.assertEqual(manifest["completed_vehicles"], 2)
        self.assertEqual(manifest["selected_vehicle_ids"], ["EV-002", "EV-009"])
        self.assertEqual({p.name for p in (output/"vehicles").iterdir()}, {"EV-002", "EV-009"})

    def test_one_failure_and_one_incomplete_do_not_skip_other_vehicles(self):
        fake = DummyCycleRunner(fail_battery="fleet_ev_002",incomplete_battery="fleet_ev_003")
        manifest, output = self.run_case(default_fleet(),fake)
        self.assertEqual(len(fake.calls),5)
        self.assertEqual((manifest["completed_vehicles"],manifest["incomplete_vehicles"],
                          manifest["failed_vehicles"]),(3,1,1))
        self.assertEqual(manifest["status"],"partial")
        self.assertEqual(manifest["vehicles"][1]["files"],{})
        self.assertIn("raw_input.csv",manifest["vehicles"][2]["files"])
        self.assertNotIn("obd_timeseries.csv",manifest["vehicles"][2]["files"])
        self.assertIn("test vehicle failure",manifest["vehicles"][1]["stop_reason"])

    def test_archive_contains_public_csvs_and_no_hidden_checkpoint(self):
        manifest, output = self.run_case(default_fleet(),DummyCycleRunner())
        self.assertTrue(control_panel.public_raw_archive(output/"team_data/fleet_csv.zip"))
        with zipfile.ZipFile(output/"team_data"/"fleet_csv.zip") as archive:
            names = archive.namelist()
            self.assertIn("team_data/raw_input.csv",names)
            self.assertIn("vehicles/EV-005/team_data/raw_input.csv",names)
            self.assertNotIn("team_data/fleet_summary.csv",names)
            self.assertFalse(any(name.endswith(".csv") and not name.endswith("/raw_input.csv") for name in names))
            self.assertFalse(any("private" in name or "checkpoint" in name or "sessions/" in name for name in names))
            for name in names:
                if name.endswith("/raw_input.csv"):
                    payload=archive.read(name)
                    self.assertFalse(payload.startswith(b"\xef\xbb\xbf"))
                    self.assertEqual(payload.decode("utf-8").splitlines()[0],
                        "vehicle_id,cycle_id,timestamp_s,voltage_v,current_a,temperature_c")
            identity = json.loads(archive.read("vehicles/EV-001/team_data/vehicle_identity.json"))
            self.assertEqual(identity["battery_id"],"fleet_ev_001")

    def test_selection_does_not_run_or_reset_unselected_batteries(self):
        fake = DummyCycleRunner()
        self.run_case(default_fleet(),fake,"first")
        spec = default_fleet()
        for index, vehicle in enumerate(spec["vehicles"]): vehicle["enabled"] = index == 0
        manifest, output = self.run_case(spec,fake,"next")
        self.assertEqual(manifest["requested_vehicles"],1)
        self.assertEqual(fake.counters["fleet_ev_001"],2)
        self.assertEqual([fake.counters[f"fleet_ev_{i:03d}"] for i in range(2,6)],[1]*4)
        values=self.raw_rows(output/"vehicles/EV-001")
        self.assertEqual([float(v["timestamp_s"]) for v in values],[20,40])
        self.assertEqual({int(v["cycle_id"]) for v in values},{2})

    def test_html_escapes_user_names(self):
        spec = default_fleet(); spec["fleet_name"] = '<script>alert("x")</script>'
        spec["vehicles"][0]["name"] = "<img src=x onerror=alert(1)>"
        _, output = self.run_case(spec,DummyCycleRunner())
        report = (output/"report.html").read_text(encoding="utf-8")
        self.assertNotIn("<script>",report); self.assertNotIn("<img ",report)
        self.assertIn("&lt;script&gt;",report)


if __name__ == "__main__":
    unittest.main()
