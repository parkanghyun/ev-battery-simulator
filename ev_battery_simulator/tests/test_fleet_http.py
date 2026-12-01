"""Loopback UI, authenticated profile saves and exact public download paths."""
from http.client import HTTPConnection
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import unittest
import zipfile
from unittest.mock import patch

import control_panel
from evsim.fleet import default_fleet


class FleetHTTPTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory(dir=Path(__file__).resolve().parent,prefix=".fleet_http_")
        self.root = Path(self.tmp.name)
        (self.root/"ui").mkdir()
        (self.root/"ui/index.html").write_text("<title>Unified studio</title>__TOKEN__",encoding="utf-8")
        (self.root/"ui/fleet.html").write_text("<title>Obsolete separate page</title>",encoding="utf-8")
        (self.root/"ui/fleet.css").write_text(".studio { display: block; }",encoding="utf-8")
        (self.root/"ui/fleet.js").write_text("// unified studio",encoding="utf-8")
        self.root_patch = patch.object(control_panel,"ROOT",self.root); self.root_patch.start()
        self.inventory_patch = patch.object(control_panel.App,"batteries",return_value=[]); self.inventory_patch.start()
        self.app = control_panel.App()
        self.server = control_panel.LocalHTTPServer(("127.0.0.1",0),control_panel.make_handler(self.app))
        self.thread = threading.Thread(target=self.server.serve_forever,daemon=True); self.thread.start()

    def tearDown(self):
        self.server.shutdown(); self.server.server_close(); self.thread.join()
        self.inventory_patch.stop(); self.root_patch.stop(); self.tmp.cleanup()

    def request(self, path, *, payload=None, token=None):
        connection = HTTPConnection("127.0.0.1",self.server.server_port,timeout=5)
        try:
            if payload is None:
                connection.request("GET",path)
            else:
                headers={"Content-Type":"application/json"}
                if token: headers["X-Run-Token"] = token
                connection.request("POST",path,json.dumps(payload),headers)
            response = connection.getresponse()
            return response.status,response.read(),response.getheader("Content-Type")
        finally:
            connection.close()

    def fake_completed_fleet(self):
        job = "20261029_180000_abcdef"
        folder = self.root/"runs"/job
        output = folder/"result"
        (output/"vehicles/EV-001/team_data").mkdir(parents=True)
        (output/"vehicles/EV-001/private").mkdir()
        (folder/"request.json").write_text(json.dumps(default_fleet()),encoding="utf-8")
        (output/"manifest.json").write_text('{"kind":"fleet_result","status":"completed","vehicles":[]}',encoding="utf-8")
        (output/"vehicles/EV-001/team_data/obd_timeseries.csv").write_text("vehicle_id\nEV-001\n",encoding="utf-8")
        (output/"vehicles/EV-001/team_data/raw_input.csv").write_text(
            "vehicle_id,cycle_id,timestamp_s,voltage_v,current_a,temperature_c\nEV-001,1,0,400,0,25\n",encoding="utf-8")
        (output/"vehicles/EV-001/team_data/observation_analysis.json").write_text(
            '{"kind":"observation_analysis","soh":{"estimate_valid":false}}',encoding="utf-8")
        (output/"vehicles/EV-001/team_data/input_readiness.csv").write_text(
            "group,status\nQdlin,needs_model_spec\n",encoding="utf-8")
        (output/"vehicles/EV-001/private/final_checkpoint.json").write_text('{"secret":1}',encoding="utf-8")
        return job

    def test_root_and_fleet_use_same_studio_with_one_new_vehicle(self):
        status,body,_ = self.request("/fleet")
        self.assertEqual(status,200); self.assertIn(self.app.token.encode(),body)
        self.assertNotIn(b"__TOKEN__",body)
        self.assertIn(b"Unified studio",body)
        self.assertEqual(self.request("/")[1],body)
        self.assertEqual(self.request("/assets/fleet.js")[0],200)
        status,css,mime = self.request("/assets/fleet.css")
        self.assertEqual(status,200); self.assertIn(b".studio",css); self.assertIn("text/css",mime)
        self.assertEqual(self.request("/assets/../history/fleet_profiles.json")[0],404)
        status,body,_ = self.request("/api/fleet")
        self.assertEqual(status,200)
        state = json.loads(body)
        self.assertEqual(len(state["profiles"]["vehicles"]),1)
        self.assertEqual(state["max_vehicles"],100)
        self.assertFalse((self.root/"history/fleet_profiles.json").exists())

    def test_profile_save_requires_token_and_survives_new_store(self):
        spec = default_fleet(); spec["vehicles"][1]["request"]["charge_kw"] = 17
        self.assertEqual(self.request("/api/fleet/save",payload=spec)[0],403)
        status,_,_ = self.request("/api/fleet/save",payload=spec,token=self.app.token)
        self.assertEqual(status,200)
        self.assertEqual(self.app.fleet_profiles().load()["vehicles"][1]["request"]["charge_kw"],17)
        status,body,_ = self.request("/api/fleet")
        self.assertEqual(status,200)
        self.assertEqual(len(json.loads(body)["profiles"]["vehicles"]),5)

    def test_profile_registration_and_removal_leave_battery_history_untouched(self):
        history = self.root/"history"
        history.mkdir()
        saved_db = history/"batteries.sqlite3"
        saved_db.write_bytes(b"existing-battery-ledger")
        spec = default_fleet()
        spec["vehicles"] = spec["vehicles"][:1]
        self.assertEqual(self.request("/api/fleet/save",payload=spec,token=self.app.token)[0],200)
        expanded = default_fleet()
        self.assertEqual(self.request("/api/fleet/save",payload=expanded,token=self.app.token)[0],200)
        expanded["vehicles"] = expanded["vehicles"][1:3]
        self.assertEqual(self.request("/api/fleet/save",payload=expanded,token=self.app.token)[0],200)
        status,body,_ = self.request("/api/fleet")
        self.assertEqual(status,200)
        self.assertEqual([v["vehicle_id"] for v in json.loads(body)["profiles"]["vehicles"]],
                         ["EV-002","EV-003"])
        self.assertEqual(saved_db.read_bytes(),b"existing-battery-ledger")

    def test_completed_vehicle_csv_survives_server_restart_but_private_stays_blocked(self):
        job = self.fake_completed_fleet()
        status,body,mime = self.request("/runs/"+job+"/vehicles/EV-001/team_data/raw_input.csv")
        self.assertEqual(status,200); self.assertIn(b"EV-001",body); self.assertIn("text/csv",mime)
        status,body,_ = self.request("/runs/"+job+"/vehicles/EV-001/team_data/observation_analysis.json")
        self.assertEqual(status,200)
        self.assertEqual(json.loads(body)["soh"]["estimate_valid"],False)
        status,body,mime = self.request("/runs/"+job+"/vehicles/EV-001/team_data/input_readiness.csv")
        self.assertEqual(status,404)
        for old in ("obd_timeseries.csv","cell_vit.csv","cycle_summary.csv","lifetime_history.csv","power_control.csv"):
            self.assertEqual(self.request("/runs/"+job+"/vehicles/EV-001/team_data/"+old)[0],404)
        for suffix in ("vehicles/EV-001/private/final_checkpoint.json",
                       "vehicles/EV-001/../../request.json","request.json"):
            self.assertEqual(self.request("/runs/"+job+"/"+suffix)[0],404)
        status,body,_ = self.request("/api/jobs/"+job)
        self.assertEqual(status,200); self.assertEqual(json.loads(body)["kind"],"fleet")

    def test_single_run_can_download_public_analysis_but_not_private_inputs(self):
        job = "20261102_120000_aabbcc"
        output = self.root/"runs"/job/"result"
        (output/"team_data").mkdir(parents=True)
        (output/"private").mkdir()
        (output/"team_data/observation_analysis.json").write_text(
            '{"kind":"observation_analysis"}',encoding="utf-8")
        (output/"team_data/input_readiness.csv").write_text("name,status\nT,available\n",encoding="utf-8")
        (output/"private/observation_analysis.json").write_text('{"secret":true}',encoding="utf-8")
        self.app.jobs[job] = dict(output=output)
        self.assertEqual(self.request("/runs/"+job+"/team_data/observation_analysis.json")[0],200)
        self.assertEqual(self.request("/runs/"+job+"/team_data/input_readiness.csv")[0],404)
        self.assertEqual(self.request("/runs/"+job+"/private/observation_analysis.json")[0],404)

    def test_only_six_column_raw_csv_and_json_archive_can_be_downloaded(self):
        job=self.fake_completed_fleet()
        output=self.root/"runs"/job/"result"
        (output/"team_data").mkdir()
        target=output/"team_data/fleet_csv.zip"
        route="/runs/"+job+"/team_data/fleet_csv.zip"
        header="vehicle_id,cycle_id,timestamp_s,voltage_v,current_a,temperature_c\nEV-001,1,0,400,0,25\n"
        with zipfile.ZipFile(target,"w") as archive:
            archive.writestr("vehicles/EV-001/team_data/raw_input.csv",header)
            archive.writestr("vehicles/EV-001/team_data/metadata.json",'{"basis":"whole_pack"}')
        self.assertEqual(self.request(route)[0],200)
        for forbidden,content in (("vehicles/EV-001/team_data/obd_timeseries.csv","old,columns\n1,2\n"),
                                  ("vehicles/EV-001/private/checkpoint.json","{}"),
                                  ("vehicles/EV-001/team_data/raw_input.csv","voltage_v,current_a\n400,1\n")):
            with zipfile.ZipFile(target,"w") as archive:
                archive.writestr(forbidden,content)
            with self.subTest(forbidden=forbidden):self.assertEqual(self.request(route)[0],404)

    def test_rejected_duplicate_ids_do_not_save_or_launch(self):
        spec = default_fleet()
        spec["vehicles"][1]["request"]["battery_id"] = spec["vehicles"][0]["request"]["battery_id"]
        status,_,_ = self.request("/api/fleet/run",payload=spec,token=self.app.token)
        self.assertEqual(status,400); self.assertEqual(self.app.jobs,{})
        self.assertFalse((self.root/"history/fleet_profiles.json").exists())


if __name__ == "__main__":
    unittest.main()
