"""Exercise the real HTTP handler without opening sockets.

These checks cover request routing/auth/publication behavior. They complement
the loopback tests; they do not claim network or browser integration coverage.
"""
from http.client import HTTPResponse
from copy import deepcopy
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import control_panel
from evsim.fleet import default_fleet


class MemorySocket:
    def __init__(self, request):
        self.input = BytesIO(request)
        self.output = BytesIO()

    def makefile(self, *args, **kwargs):
        return self.input

    def sendall(self, data):
        self.output.write(data)


class StudioRouteTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory(dir=Path(__file__).resolve().parent,prefix=".studio_routes_")
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        (self.root/"ui").mkdir()
        (self.root/"ui/index.html").write_text("<title>Shared studio</title>__TOKEN__",encoding="utf-8")
        (self.root/"ui/fleet.html").write_text("<title>Old separate screen</title>",encoding="utf-8")
        (self.root/"ui/fleet.css").write_text(".studio { display: block; }",encoding="utf-8")
        (self.root/"ui/fleet.js").write_text("// shared studio",encoding="utf-8")
        root_patch = patch.object(control_panel,"ROOT",self.root)
        root_patch.start(); self.addCleanup(root_patch.stop)
        inventory_patch = patch.object(control_panel.App,"batteries",return_value=[])
        inventory_patch.start(); self.addCleanup(inventory_patch.stop)
        self.app = control_panel.App()
        self.server = SimpleNamespace(server_port=8766)

    def request(self, path, *, payload=None, authenticated=False, origin=None):
        body = b"" if payload is None else json.dumps(payload).encode("utf-8")
        method = "GET" if payload is None else "POST"
        headers = ["Host: 127.0.0.1:8766"]
        if payload is not None:
            headers += ["Content-Type: application/json",f"Content-Length: {len(body)}"]
        if authenticated: headers.append("X-Run-Token: "+self.app.token)
        if origin: headers.append("Origin: "+origin)
        raw = (f"{method} {path} HTTP/1.1\r\n"+"\r\n".join(headers)+"\r\n\r\n").encode("ascii")+body
        socket = MemorySocket(raw)
        control_panel.make_handler(self.app)(socket,("127.0.0.1",12345),self.server)
        response = HTTPResponse(MemorySocket(socket.output.getvalue()))
        response.begin()
        return response.status,response.read(),response.getheader("Content-Type")

    def test_root_and_both_legacy_fleet_urls_serve_same_tokenized_page(self):
        root = self.request("/")
        self.assertEqual(root[0],200)
        self.assertIn(self.app.token.encode(),root[1])
        self.assertNotIn(b"__TOKEN__",root[1])
        self.assertNotIn(b"Old separate screen",root[1])
        for path in ("/fleet","/fleet/"):
            with self.subTest(path=path):
                self.assertEqual(self.request(path),root)

    def test_only_exact_studio_assets_are_published(self):
        for path,mime in (("/assets/fleet.css","text/css"),
                          ("/assets/fleet.js","text/javascript")):
            with self.subTest(path=path):
                status,_,content_type = self.request(path)
                self.assertEqual(status,200)
                self.assertIn(mime,content_type)
        self.assertEqual(self.request("/assets/../history/batteries.sqlite3")[0],404)
        self.assertEqual(self.request("/assets/unknown.js")[0],404)

    def test_new_profile_inventory_and_authenticated_existing_five_preservation(self):
        status,body,_ = self.request("/api/fleet")
        self.assertEqual(status,200)
        state = json.loads(body)
        self.assertEqual(state["max_vehicles"],100)
        self.assertEqual(len(state["profiles"]["vehicles"]),1)
        self.assertFalse((self.root/"history/fleet_profiles.json").exists())
        spec = default_fleet()
        spec["vehicles"][4]["request"]["battery_id"] = "already_used_pack"
        self.assertEqual(self.request("/api/fleet/save",payload=spec)[0],403)
        self.assertEqual(self.request("/api/fleet/save",payload=spec,authenticated=True,
                                      origin="https://unrelated.example")[0],403)
        self.assertEqual(self.request("/api/fleet/save",payload=spec,authenticated=True)[0],200)
        status,body,_ = self.request("/api/fleet")
        self.assertEqual(status,200)
        self.assertEqual(json.loads(body)["profiles"],spec)

    def test_six_registrations_keep_only_explicit_execution_selection(self):
        spec = default_fleet()
        extra = deepcopy(spec["vehicles"][0])
        extra.update(vehicle_id="EV-006", name="등록만 한 차량", enabled=False)
        extra["request"]["battery_id"] = "fleet_ev_006"
        spec["vehicles"].append(extra)
        for vehicle in spec["vehicles"]:
            vehicle["enabled"] = vehicle["vehicle_id"] in ("EV-002", "EV-005")
        status,body,_ = self.request("/api/fleet/save",payload=spec,authenticated=True)
        self.assertEqual(status,200)
        state = json.loads(self.request("/api/fleet")[1])
        self.assertEqual(state["max_vehicles"],100)
        self.assertEqual(state["profiles"],spec)
        self.assertEqual([v["vehicle_id"] for v in state["profiles"]["vehicles"] if v["enabled"]],
                         ["EV-002", "EV-005"])

    def test_one_hundred_profile_request_above_old_body_limit_round_trips(self):
        spec = default_fleet()
        template = deepcopy(spec["vehicles"][0])
        spec["vehicles"] = []
        for index in range(100):
            vehicle = deepcopy(template)
            vehicle.update(vehicle_id=f"EV-{index+1:03d}", name=f"등록 차량 {index+1}",
                           enabled=index in (0, 99))
            vehicle["request"].update(battery_id=f"registered_{index+1:03d}", driving_mode="general",
                                      distance_km=.05, speed_kph=20)
            spec["vehicles"].append(vehicle)
        self.assertGreater(len(json.dumps(spec).encode("utf-8")),16_384)
        self.assertEqual(self.request("/api/fleet/save",payload=spec,authenticated=True)[0],200)
        state = json.loads(self.request("/api/fleet")[1])
        self.assertEqual(state["profiles"],spec)
        self.assertEqual([v["vehicle_id"] for v in state["profiles"]["vehicles"] if v["enabled"]],
                         ["EV-001", "EV-100"])

    def test_registration_removal_does_not_delete_or_reset_battery_ledger(self):
        history = self.root/"history"; history.mkdir()
        database = history/"batteries.sqlite3"
        database.write_bytes(b"existing-physical-state")
        spec = default_fleet()
        self.assertEqual(self.request("/api/fleet/save",payload=spec,authenticated=True)[0],200)
        spec["vehicles"] = spec["vehicles"][2:3]
        self.assertEqual(self.request("/api/fleet/save",payload=spec,authenticated=True)[0],200)
        self.assertEqual(database.read_bytes(),b"existing-physical-state")
        self.assertEqual(self.app.fleet_profiles().load()["vehicles"][0]["vehicle_id"],"EV-003")

    def test_single_and_fleet_analysis_are_public_but_private_input_is_not(self):
        for is_fleet in (False,True):
            job = "20261102_120000_"+("aabbcc" if is_fleet else "ddeeff")
            folder = self.root/"runs"/job
            output = folder/"result"
            target = output/"vehicles/EV-001" if is_fleet else output
            (target/"team_data").mkdir(parents=True)
            (target/"private").mkdir()
            (target/"team_data/observation_analysis.json").write_text(
                '{"kind":"observation_analysis","soh":{"estimate_valid":false}}',encoding="utf-8")
            (target/"team_data/input_readiness.csv").write_text(
                "group,status\nQdlin,needs_model_spec\n",encoding="utf-8")
            (target/"team_data/raw_input.csv").write_text(
                "vehicle_id,cycle_id,timestamp_s,voltage_v,current_a,temperature_c\nEV-001,1,0,400,0,25\n",encoding="utf-8")
            (target/"private/plant_states.csv").write_text("hidden_truth\n1\n",encoding="utf-8")
            if is_fleet:
                (folder/"request.json").write_text(json.dumps(default_fleet()),encoding="utf-8")
            else:
                self.app.jobs[job] = dict(output=output)
            prefix = "/runs/"+job+("/vehicles/EV-001" if is_fleet else "")
            with self.subTest(is_fleet=is_fleet):
                status,body,_ = self.request(prefix+"/team_data/observation_analysis.json")
                self.assertEqual(status,200)
                self.assertFalse(json.loads(body)["soh"]["estimate_valid"])
                status,body,mime = self.request(prefix+"/team_data/input_readiness.csv")
                self.assertEqual(status,404)
                status,body,mime = self.request(prefix+"/team_data/raw_input.csv")
                self.assertEqual(status,200); self.assertIn(b"voltage_v,current_a,temperature_c",body)
                self.assertIn("text/csv",mime)
                self.assertEqual(self.request(prefix+"/private/plant_states.csv")[0],404)
                self.assertEqual(self.request(prefix+"/team_data/../private/plant_states.csv")[0],404)
                for old in ("obd_timeseries.csv","cell_vit.csv","cycle_summary.csv","lifetime_history.csv"):
                    self.assertEqual(self.request(prefix+"/team_data/"+old)[0],404)


if __name__ == "__main__":
    unittest.main()
