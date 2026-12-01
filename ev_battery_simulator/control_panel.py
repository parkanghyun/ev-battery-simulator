"""Local-only control panel. Runs simulations in an isolated child process."""
import argparse
import csv
import errno
from html import escape
from http.client import HTTPConnection, HTTPException
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
import os
from pathlib import Path
import re
import secrets
import subprocess
import sys
import threading
from urllib.parse import urlparse
import webbrowser
import zipfile

from evsim.config import ConfigError, ROOT
from evsim.web_config import from_web,preview
from evsim.fleet import MAX_VEHICLES, FleetProfiles, public_fleet_file, validate_fleet

PUBLIC_FILES = {
    "report.html", "team_data/raw_input.csv", "team_data/metadata.json",
    "team_data/model_contract.json", "team_data/observation_analysis.json",
    "team_data/vehicle_identity.json",
}
APP_ID="ev_battery_simulator"
UI_VERSION="fleet_registry_100_m50t_grouped_raw6_v7"


def web_battery_config():
    """Match the explicit preset used by from_web; never infer it from old ledgers."""
    from evsim.config import ROOT as config_root, read_config
    return read_config(config_root / "configs/m50t_dfn.json")


def public_raw_archive(path):
    """An older downloadable ZIP must not bypass the six-column boundary."""
    columns=["vehicle_id","cycle_id","timestamp_s","voltage_v","current_a","temperature_c"]
    try:
        with zipfile.ZipFile(path) as archive:
            csv_count=0
            for entry in archive.infolist():
                if entry.is_dir():
                    continue
                name=entry.filename
                if name.startswith("/") or "\\" in name or ".." in name.split("/"):
                    return False
                if name not in ("team_data/raw_input.csv","team_data/fleet_manifest.json") and not public_fleet_file(name):
                    return False
                if name.endswith(".csv"):
                    if not name.endswith("/raw_input.csv"):
                        return False
                    with archive.open(entry) as handle:
                        line=handle.readline(4097)
                    if len(line)>4096 or next(csv.reader([line.decode("utf-8-sig")]),[])!=columns:
                        return False
                    csv_count+=1
                elif not name.endswith(".json"):
                    return False
            return csv_count>0
    except (OSError,ValueError,UnicodeError,RuntimeError,zipfile.BadZipFile,csv.Error):
        return False


class LocalHTTPServer(ThreadingHTTPServer):
    allow_reuse_address=False


def local_response(port,path):
    """Direct loopback only: no proxy, redirects, or unlimited response body."""
    connection=HTTPConnection("127.0.0.1",port,timeout=2)
    try:
        connection.request("GET",path)
        response=connection.getresponse()
        return response.status,response.read(131072).decode("utf-8",errors="replace")
    finally:
        connection.close()


def existing_control_panel(port):
    try:
        status,body=local_response(port,"/api/health")
        if status==200:
            health=json.loads(body)
            return (health.get("service")==APP_ID and
                os.path.normcase(health.get("workspace",""))==os.path.normcase(str(ROOT.resolve())))
        # Compatibility with an already-running version that predates health.
        status,body=local_response(port,"/")
        return status==200 and all(marker in body for marker in
            ("/api/run","X-Run-Token","/calibration/report.html"))
    except (OSError,HTTPException,ValueError,TypeError,AttributeError):
        return False


def existing_panel_capabilities(port):
    """Trust capacity only after the health response confirms this workspace.

    An older own server can omit capacity in health. Its existing fleet route
    then provides the limit, or None marks a verified but stale own server.
    """
    try:
        status,body=local_response(port,"/api/health")
        if status!=200:
            return None
        health=json.loads(body)
        if (health.get("service")!=APP_ID or
                os.path.normcase(health.get("workspace",""))!=os.path.normcase(str(ROOT.resolve()))):
            return None
        capacity=health.get("max_vehicles")
        if type(capacity) is not int or capacity<1:
            capacity=None
            try:
                status,body=local_response(port,"/api/fleet")
                if status==200:
                    candidate=json.loads(body).get("max_vehicles")
                    if type(candidate) is int and candidate>0:
                        capacity=candidate
            except (OSError,HTTPException,ValueError,TypeError,AttributeError):
                pass
        return {"max_vehicles":capacity,"ui_version":health.get("ui_version")}
    except (OSError,HTTPException,ValueError,TypeError,AttributeError):
        return None


def open_panel_url(url,no_open):
    if not no_open:
        try:
            webbrowser.open(url)
        except (OSError,webbrowser.Error):
            print(f"브라우저 주소창에 입력하세요: {url}",flush=True)


class App:
    def __init__(self):
        self.token = secrets.token_urlsafe(24)
        self.jobs = {}
        self.lock = threading.Lock()

    def fleet_profiles(self):
        return FleetProfiles(ROOT / "history" / "fleet_profiles.json")

    def fleet_output(self, job_id):
        if not re.fullmatch(r"\d{8}_\d{6}_[0-9a-f]{6}", job_id):
            return None
        folder = ROOT / "runs" / job_id
        if folder.resolve().parent != (ROOT / "runs").resolve():
            return None
        try:
            request = json.loads((folder / "request.json").read_text(encoding="utf-8"))
            return folder / "result" if request.get("kind") == "fleet_request" else None
        except (OSError, ValueError, AttributeError):
            return None

    def latest_fleet(self):
        current_model=web_battery_config()["battery"]["parameter_set"]
        for path in sorted((ROOT / "runs").glob("*/result/manifest.json"), reverse=True):
            job_id = path.parent.parent.name
            output = self.fleet_output(job_id)
            if output is None:
                continue
            try:
                summary = json.loads(path.read_text(encoding="utf-8"))
                # Never present a past E78 (or unlabelled) run as the current
                # M50T default. Historical files and direct downloads remain.
                if summary.get("kind") == "fleet_result" and summary.get("parameter_set")==current_model:
                    return dict(job_id=job_id, summary=summary,
                                model_diagnostics_by_vehicle=self.fleet_model_diagnostics(output, summary))
            except (OSError, ValueError):
                continue
        return None

    @staticmethod
    def model_diagnostics(output):
        """Local display only; this file is never a public CSV/download input."""
        try:
            values=json.loads((output / "private/dfn_aging_diagnostics.json").read_text(encoding="utf-8"))
            return values if isinstance(values,dict) else {}
        except (OSError,ValueError):
            return {}

    def fleet_model_diagnostics(self,output,summary):
        values={}
        parent=(output / "vehicles").resolve()
        for vehicle in summary.get("vehicles",[]):
            vehicle_id=vehicle.get("vehicle_id","")
            if not isinstance(vehicle_id,str) or not re.fullmatch(r"[A-Za-z0-9_-]+",vehicle_id):
                continue
            target=parent / vehicle_id
            if target.resolve().parent==parent:
                diagnostics=self.model_diagnostics(target)
                if diagnostics:
                    values[vehicle_id]=diagnostics
        return values

    def fleet_state(self):
        with self.lock:
            running = [(key, job) for key, job in self.jobs.items() if job["process"].poll() is None]
        return dict(profiles=self.fleet_profiles().load(), batteries=self.batteries(),
            max_vehicles=MAX_VEHICLES,
            busy=bool(running), active_job_id=next(
                (key for key, job in running if job.get("kind") == "fleet"), None),
            latest_run=self.latest_fleet())

    def start_fleet(self, payload):
        spec = validate_fleet(payload)
        if not any(item["enabled"] for item in spec["vehicles"]):
            raise ConfigError("실행할 차량을 한 대 이상 선택하세요.")
        with self.lock:
            if any(job["process"].poll() is None for job in self.jobs.values()):
                raise ConfigError("이미 실행 중인 시뮬레이션이 있습니다.")
            self.fleet_profiles().save(spec)
            job_id = datetime.now().strftime("%Y%m%d_%H%M%S_") + secrets.token_hex(3)
            folder = ROOT / "runs" / job_id
            folder.mkdir(parents=True, exist_ok=False)
            path = folder / "request.json"
            path.write_text(json.dumps(spec, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
            output = folder / "result"
            log_path = folder / "worker.log"
            env = dict(os.environ, PYTHONUTF8="1", PYBAMM_DISABLE_TELEMETRY="true")
            flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
            with log_path.open("w", encoding="utf-8") as logfile:
                process = subprocess.Popen(
                    [sys.executable, str(ROOT / "run_fleet.py"), "--config", str(path),
                     "--output", str(output)], cwd=ROOT, stdout=logfile, stderr=subprocess.STDOUT,
                    env=env, creationflags=flags)
            self.jobs[job_id] = dict(process=process, folder=folder, output=output,
                                     log=log_path, kind="fleet")
            return job_id

    def batteries(self, store=None):
        """Expose observed summaries only; never checkpoints or plant labels."""
        if store is None:
            from evsim.history import HistoryStore
            from evsim.backend import history_db_path
            store=HistoryStore(history_db_path(web_battery_config()))
        allowed={"lifetime_elapsed_s","odometer_km","efc_discharge","soc_bms_pct",
                 "soh_bms_pct","soh_estimation_status","cumulative_charge_ah",
                 "cumulative_discharge_ah","completed_cycles","last_cycle_id"}
        result=[]
        for record in store.list_batteries():
            entries=store.sessions(record["battery_id"])
            latest=entries[-1]["summary"] if entries else {}
            summary={key:value for key,value in latest.items() if key in allowed and
                     isinstance(value,(str,int,float,bool,type(None)))}
            result.append(dict(battery_id=record["battery_id"],revision=record["revision"],
                updated_at=record["updated_at"],summary=summary))
        return result

    def start(self, payload):
        if isinstance(payload, dict) and payload.get("kind") == "fleet_request":
            return self.start_fleet(payload)
        config = from_web(payload)
        with self.lock:
            if any(job["process"].poll() is None for job in self.jobs.values()):
                raise ConfigError("A simulation is already running")
            job_id = datetime.now().strftime("%Y%m%d_%H%M%S_") + secrets.token_hex(3)
            folder = ROOT / "runs" / job_id
            folder.mkdir(parents=True, exist_ok=False)
            path = folder / "request.json"
            path.write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")
            output = folder / "result"
            log_path = folder / "worker.log"
            env = dict(os.environ, PYTHONUTF8="1", PYBAMM_DISABLE_TELEMETRY="true")
            flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
            with log_path.open("w", encoding="utf-8") as logfile:
                script=("run_cycles.py" if "cycling" in config else
                        "run_lifetime.py" if config.get("lifetime",{}).get("enabled") else
                        "compare_driving.py" if payload.get("compare_driving",False) else "simulate.py")
                process = subprocess.Popen(
                    [sys.executable, str(ROOT / script), "--config", str(path),
                     "--output", str(output)], cwd=ROOT, stdout=logfile, stderr=subprocess.STDOUT,
                    env=env, creationflags=flags)
            self.jobs[job_id] = {"process": process, "folder": folder, "output": output,
                                 "log": log_path}
            return job_id

    def status(self, job_id):
        with self.lock:
            job = self.jobs.get(job_id)
        if job is None:
            output = self.fleet_output(job_id)
            if output is not None and (output / "manifest.json").is_file():
                metadata = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
                if metadata.get("kind") == "fleet_result":
                    return dict(job_id=job_id, state="completed", kind="fleet", summary=metadata,
                                model_diagnostics_by_vehicle=self.fleet_model_diagnostics(output,metadata),
                                report_url=f"/runs/{job_id}/report.html", log="")
            raise KeyError(job_id)
        code = job["process"].poll()
        state = "running" if code is None else "completed" if code == 0 else "failed"
        result = {"job_id": job_id, "state": state,
                  "log": job["log"].read_text(encoding="utf-8", errors="replace")[-6000:]}
        if job.get("kind") == "fleet":
            result["kind"] = "fleet"
            progress_path = job["output"] / "fleet_progress.json"
            if progress_path.is_file():
                result["progress"] = json.loads(progress_path.read_text(encoding="utf-8"))
        if state == "completed":
            metadata = json.loads((job["output"] / "manifest.json").read_text(encoding="utf-8"))
            result.update(summary=metadata, report_url=f"/runs/{job_id}/report.html")
            if metadata.get("kind")=="fleet_result":
                result["model_diagnostics_by_vehicle"]=self.fleet_model_diagnostics(job["output"],metadata)
            else:
                result["model_diagnostics"]=self.model_diagnostics(job["output"])
        return result


def make_handler(app):
    class Handler(BaseHTTPRequestHandler):
        def send(self, code, data, mime):
            self.send_response(code)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(data)

        def as_json(self, code, obj):
            self.send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"),
                      "application/json; charset=utf-8")

        def do_GET(self):
            path = urlparse(self.path).path
            if path in ("/", "/fleet", "/fleet/"):
                page = (ROOT / "ui/index.html").read_text(encoding="utf-8")
                # Browser drafts and running-job recovery are model-specific.
                # Existing E78 browser data and files remain untouched.
                model=web_battery_config()["battery"]["parameter_set"]
                meta='<meta name="battery-model" content="'+escape(model,quote=True)+'">'
                page=page.replace("<head>","<head>\n"+meta,1) if "<head>" in page else meta+page
                self.send(200, page.replace("__TOKEN__", app.token).encode("utf-8"), "text/html; charset=utf-8")
            elif path in ("/assets/fleet.css", "/assets/fleet.js", "/assets/pretendard.woff2"):
                name = path.removeprefix("/assets/")
                target = ROOT / "ui" / name
                if not target.is_file():
                    self.as_json(404, {"error":"Asset not found"})
                    return
                mime = {".css":"text/css; charset=utf-8", ".js":"text/javascript; charset=utf-8",
                        ".woff2":"font/woff2"}[target.suffix]
                self.send(200, target.read_bytes(), mime)
            elif path=="/api/health":
                from evsim.vehicle_calibration import calibrated_vehicle_overrides
                vehicle=calibrated_vehicle_overrides() or {}
                self.as_json(200,{"service":APP_ID,"workspace":str(ROOT.resolve()),
                                  "max_vehicles":MAX_VEHICLES,"ui_version":UI_VERSION,
                                  "battery_backend":"DFN/P2D","legacy_2rc_history_preserved":True,
                                  "battery_parameter_set":web_battery_config()["battery"]["parameter_set"],
                                  "vehicle_demand_model":vehicle.get("power_model",{}).get("model_id"),
                                  "vehicle_calibration_sha256":vehicle.get("power_model",{}).get("calibration_sha256")})
            elif path=="/api/batteries":
                try:
                    self.as_json(200,{"batteries":app.batteries()})
                except (ValueError,OSError,ImportError) as exc:
                    self.as_json(500,{"error":str(exc)})
            elif path=="/api/fleet":
                try:
                    self.as_json(200, app.fleet_state())
                except (ValueError, OSError, ImportError) as exc:
                    self.as_json(500, {"error":str(exc)})
            elif path=="/calibration/report.html":
                target=ROOT/"calibration/report.html"
                if target.exists():
                    self.send(200,target.read_bytes(),"text/html; charset=utf-8")
                else:
                    self.as_json(404,{"error":"Calibration report not generated"})
            elif path.startswith("/api/jobs/"):
                try:
                    self.as_json(200, app.status(path.removeprefix("/api/jobs/")))
                except KeyError:
                    self.as_json(404, {"error": "Unknown run"})
            elif path.startswith("/runs/"):
                parts = path.split("/", 3)
                if len(parts) != 4:
                    self.as_json(404, {"error": "Unknown public file"})
                    return
                fleet_output = app.fleet_output(parts[2])
                if fleet_output is not None and public_fleet_file(parts[3]):
                    target = fleet_output / parts[3]
                elif (parts[2] in app.jobs and app.jobs[parts[2]].get("kind") != "fleet"
                      and parts[3] in PUBLIC_FILES):
                    target = app.jobs[parts[2]]["output"] / parts[3]
                else:
                    self.as_json(404, {"error": "Unknown public file"})
                    return
                if not target.resolve().is_relative_to((ROOT / "runs").resolve()):
                    self.as_json(404, {"error": "Unknown public file"})
                    return
                if not target.is_file():
                    self.as_json(404, {"error": "Run is not ready"})
                    return
                if target.suffix==".zip" and not public_raw_archive(target):
                    self.as_json(404, {"error":"Archive does not follow the six-column public format"})
                    return
                mime = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
                if target.suffix == ".csv":
                    mime = "text/csv; charset=utf-8"
                self.send(200, target.read_bytes(), mime)
            else:
                self.as_json(404, {"error": "Not found"})

        def do_POST(self):
            expected_origin = f"http://127.0.0.1:{self.server.server_port}"
            if (self.path not in ("/api/run","/api/preview","/api/fleet/save","/api/fleet/run") or self.headers.get("X-Run-Token") != app.token or
                    self.headers.get("Origin") not in (None, expected_origin) or
                    self.headers.get("Content-Type", "").split(";")[0] != "application/json"):
                self.as_json(403, {"error": "Invalid local request"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                maximum = 262_144 if self.path in ("/api/fleet/save", "/api/fleet/run") else 16_384
                if not 0 < length <= maximum:
                    raise ConfigError("Invalid request size")
                payload = json.loads(self.rfile.read(length))
                if self.path=="/api/preview":
                    self.as_json(200,preview(payload))
                elif self.path=="/api/fleet/save":
                    self.as_json(200, {"profiles":app.fleet_profiles().save(payload)})
                elif self.path=="/api/fleet/run":
                    self.as_json(202, {"job_id":app.start_fleet(payload)})
                else:
                    self.as_json(202, {"job_id": app.start(payload)})
            except (ValueError, ConfigError) as exc:
                self.as_json(400, {"error": str(exc)})
            except OSError as exc:
                self.as_json(500, {"error": str(exc)})

        def log_message(self, *_):
            pass
    return Handler


def main(argv=None):
    parser = argparse.ArgumentParser(description="EV Battery Simulator local control panel")
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--no-open", action="store_true")
    parser.add_argument("--fleet", action="store_true", help="Open the unified studio with fleet mode on")
    args = parser.parse_args(argv)
    if not 1<=args.port<=65535:
        parser.error("port must be between1 and65535")
    server=None
    # Fallback is enabled only after identifying an older server from this
    # workspace. An unrelated service on the primary port is never taken over.
    for port in range(args.port,min(args.port+5,65536)):
        url=f"http://127.0.0.1:{port}/"+("fleet" if args.fleet else "")
        try:
            server=LocalHTTPServer(("127.0.0.1",port),make_handler(App()))
            break
        except OSError as exc:
            busy=getattr(exc,"winerror",None)==10048 or exc.errno in (errno.EADDRINUSE,10048)
            if not busy:
                print(f"Cannot open local control panel: {exc}",file=sys.stderr)
                return 2
            capabilities=existing_panel_capabilities(port) if existing_control_panel(port) else None
            if port==args.port and capabilities is None:
                print(f"Cannot open local control panel: {exc}",file=sys.stderr)
                return 2
            if (capabilities and (capabilities["max_vehicles"] or 0)>=MAX_VEHICLES
                    and capabilities.get("ui_version")==UI_VERSION):
                print(f"이미 실행 중인 시뮬레이터를 엽니다: {url}",flush=True)
                open_panel_url(url,args.no_open)
                return 0
            if port==args.port:
                print(f"기존 화면은 이전 버전입니다. 기존 계산은 유지하고 새 포트에서 엽니다: {port+1}번부터 확인",flush=True)
    if server is None:
        print(f"Cannot open local control panel: 사용할 수 있는 포트가 없습니다 ({args.port}~{min(args.port+4,65535)}). 기존 서버와 계산은 종료하지 않았습니다.",file=sys.stderr)
        return 2
    url = f"http://127.0.0.1:{server.server_port}/"+("fleet" if args.fleet else "")
    print(f"EV Battery Simulator: {url}", flush=True)
    print("Keep this window open. Press Ctrl+C to stop.", flush=True)
    open_panel_url(url,args.no_open)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
