"""Plan, stage and explicitly apply a tightly allowlisted M50T research release.

Default operation writes a local hash manifest only. --stage uploads into an
isolated deployment directory; --apply separately backs up and replaces only
manifest files. No service is restarted, model run launched, or history changed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = "/home/ubuntu/battery-simulator"
EXACT = {"echem/engine.py", "echem/weighted_parallel.py", "echem/m50t_candidate.py",
         "calibration/m50t_initial_state.json",
         "tools/compare_m50t_grouping.py", "tools/fit_m50t_bol.py", "tools/deploy_m50t_research.py",
         "tools/build_m50t_evidence_catalog.py", "datasets/m50t_evidence_catalog.json",
         "tests/test_weighted_parallel.py", "tests/test_composite_engine.py"}
DATA_PREFIXES = tuple(f"datasets/{name}/" for name in
                      ("m50t_parallel", "m50t_calendar", "m50t_cycling"))


def allowed(name):
    path = PurePosixPath(name)
    if path.is_absolute() or str(path) != name or ".." in path.parts or "__pycache__" in path.parts:
        return False
    if name in EXACT:
        return True
    if name.startswith(DATA_PREFIXES):
        # Acquisition/extraction code and original author reference code travel
        # as provenance files only; this utility never imports or executes them.
        return path.suffix.lower() in {".json", ".csv", ".txt", ".md", ".mat", ".npz",
                                       ".mpr", ".mpt", ".py", ".jl", ".m", ".mat_segment"} or path.name.upper() in {
                                       "LICENSE", "LICENCE", "COPYING", "NOTICE"}
    return ((name.startswith("echem/m50t_") or name.startswith("tools/m50t_") or
             name.startswith("tests/test_m50t_")) and path.suffix == ".py") or (
             path.parent == PurePosixPath("docs") and path.name.upper().startswith("M50T")
             and path.suffix.lower() in {".md", ".txt", ".json"})


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sources():
    candidates = [ROOT/name for name in EXACT]
    for folder in ["echem", "tools", "tests", "docs", "datasets/m50t_parallel",
                   "datasets/m50t_calendar", "datasets/m50t_cycling"]:
        location = ROOT/folder
        if location.is_dir():
            candidates.extend(p for p in location.rglob("*") if p.is_file())
    result = []
    for path in sorted(set(candidates)):
        if not path.is_file():
            continue
        name = path.relative_to(ROOT).as_posix()
        if not allowed(name):
            continue
        if path.is_symlink() or not path.resolve().is_relative_to(ROOT.resolve()):
            raise ValueError(f"Local source escapes project or is a link: {name}")
        result.append({"path": name, "bytes": path.stat().st_size, "sha256": sha(path)})
    if sum(item["bytes"] for item in result) > 128*1024*1024:
        raise ValueError("Research release exceeds the explicit 128 MiB transfer bound")
    return result


REMOTE = r'''
import hashlib,json,os,pathlib,shutil,subprocess,tarfile,tempfile
workspace=pathlib.Path(CONFIG["workspace"])
expected=workspace/".internal/ev_battery_electrochemical"
target=(workspace/"code/battery").resolve(strict=True)
if target != expected.resolve(strict=True): raise RuntimeError("Battery alias does not resolve to expected sibling project")
release=CONFIG["release"]
stage=workspace/".internal/deployments"/release
backup=workspace/".internal/backups"/release
agents=workspace/"AGENTS.md"
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def checked(root,name):
 p=root/name
 if not p.resolve().is_relative_to(root.resolve()):raise RuntimeError("Path escapes intended root: "+name)
 return p
def workers():
 active=[];parents={};commands={}
 physics_names={"compare_m50t_grouping.py","fit_m50t_bol.py","run_saved_study.py",
   "run_dfn_study.py","resume_100_cycle_study.py","durable_cycle_simulator.py",
   "dfn_durable_cycle_simulator.py","complete_100_cycle_study.py","run_dfn.py",
   "benchmark_host_cycle.py","benchmark_cycle_speed.py","benchmark_cruise_transitions.py"}
 for directory in pathlib.Path("/proc").glob("[0-9]*"):
  try:
   parts=[p.decode(errors="replace") for p in (directory/"cmdline").read_bytes().split(b"\0") if p]
   parents[int(directory.name)]=int((directory/"stat").read_text().rsplit(")",1)[1].split()[1])
   commands[int(directory.name)]=parts
   names=[pathlib.Path(p).name for p in parts]
   relevant=any("ev_battery_electrochemical/" in p or "ev_battery_simulator/" in p for p in parts) or bool(physics_names.intersection(names))
   if relevant and "control_panel.py" not in names:
    active.append({"pid":int(directory.name),"programs":[p for p in names if p.endswith(".py")]})
  except (FileNotFoundError,PermissionError,ProcessLookupError):pass
 main=subprocess.run(["systemctl","show","battery-simulator.service","--property=MainPID","--value"],capture_output=True,text=True)
 owner=int(main.stdout.strip() or "0")
 descendants={owner} if owner else set()
 while True:
  enlarged=descendants|{pid for pid,ppid in parents.items() if ppid in descendants}
  if enlarged==descendants:break
  descendants=enlarged
 children=sorted(descendants-{owner})
 if children:raise RuntimeError("UI service still owns child processes: "+json.dumps(children))
 if active:raise RuntimeError("Existing project computation/processes: "+json.dumps(active))
 service=subprocess.run(["systemctl","is-active","taxi-dfn-study.service"],capture_output=True,text=True)
 if service.stdout.strip() in {"active","activating"}:raise RuntimeError("Taxi study service is active")
def paths():
 result={item["path"]:checked(target,item["path"]) for item in CONFIG["files"]}
 if any(path.is_symlink() for path in result.values()):raise RuntimeError("Refusing replacement of a linked source file")
 return result
def current():
 return {name:(digest(path) if path.is_file() else None) for name,path in paths().items()}
def write(p,obj):p.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding="utf-8")
def payload():
 archive=tarfile.open(stage/"payload.tar.gz","r:gz")
 expected_names={"manifest.json"}|{"files/"+f["path"] for f in CONFIG["files"]}
 if {member.name for member in archive.getmembers()} != expected_names:raise RuntimeError("Unexpected archive member")
 packed=json.load(archive.extractfile("manifest.json"))
 if packed != CONFIG:raise RuntimeError("Packed manifest differs from requested release")
 result={}
 for item in CONFIG["files"]:
  member=archive.getmember("files/"+item["path"])
  if not member.isfile() or member.size != item["bytes"]:raise RuntimeError("Payload size/type mismatch")
  data=archive.extractfile(member).read()
  if hashlib.sha256(data).hexdigest() != item["sha256"]:raise RuntimeError("Payload digest mismatch")
  result[item["path"]]=data
 return result
action=CONFIG.pop("_action")
if action=="prepare":
 workers()
 if stage.exists():raise RuntimeError("Release staging directory already exists; use a fresh release name")
 stage.mkdir(parents=True)
 receipt={"agents_sha256":digest(agents),"before":current(),"target":str(target),"release":release}
 write(stage/"stage_receipt.json",receipt)
 print(json.dumps({"status":"staging_prepared","release":release,"files":len(CONFIG["files"])}))
elif action=="verify":
 payload()
 print(json.dumps({"status":"staged_verified_not_applied","release":release,"files":len(CONFIG["files"])}))
elif action=="apply":
 data=payload()
 receipt=json.loads((stage/"stage_receipt.json").read_text())
 if digest(agents)!=receipt["agents_sha256"]:raise RuntimeError("Server AGENTS changed since staging; review before proceeding")
 if current()!=receipt["before"]:raise RuntimeError("Server source changed since staging; refusing overwrite")
 workers()
 if backup.exists():raise RuntimeError("Backup directory exists; refusing to overwrite saved originals")
 backup.mkdir(parents=True)
 originals=paths()
 for name,path in originals.items():
  if receipt["before"][name] is not None:
   destination=checked(backup,name);destination.parent.mkdir(parents=True,exist_ok=True)
   shutil.copy2(path,destination)
   if digest(destination)!=receipt["before"][name]:raise RuntimeError("Backup verification failed")
 write(backup/"backup_manifest.json",receipt)
 applied=[]
 try:
  for name,path in originals.items():
   checked(target,name);path.parent.mkdir(parents=True,exist_ok=True)
   fd,tempname=tempfile.mkstemp(prefix=".m50t-release-",dir=path.parent)
   try:
    with os.fdopen(fd,"wb") as handle:handle.write(data[name]);handle.flush();os.fsync(handle.fileno())
    os.chmod(tempname,0o644)
    os.replace(tempname,path)
   finally:
    if os.path.exists(tempname):os.unlink(tempname)
   applied.append(name)
  final=current()
  if final!={item["path"]:item["sha256"] for item in CONFIG["files"]}:raise RuntimeError("Installed digest mismatch")
 except BaseException:
  for name in reversed(applied):
   path=checked(target,name)
   if receipt["before"][name] is None:path.unlink(missing_ok=True)
   else:shutil.copy2(checked(backup,name),path)
  raise
 result={"status":"applied_verified_no_service_restart","release":release,"files":len(final),
         "target":str(target),"backup":str(backup),"source_sha256":final,
         "engine_previous_sha256":receipt["before"].get("echem/engine.py")}
 write(stage/"deployment_receipt.json",result)
 print(json.dumps(result))
else:raise RuntimeError("Unknown deployment action")
'''


def remote(host, manifest, action):
    configuration = dict(manifest, _action=action)
    script = "CONFIG="+repr(configuration)+"\n"+REMOTE
    completed = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8",
                                host, "python3 -"], input=script, text=True,
                               encoding="utf-8", capture_output=True, check=False)
    if completed.returncode:
        raise RuntimeError(completed.stderr.strip() or completed.stdout.strip())
    print(completed.stdout.strip())


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host",default="battery-dfn")
    parser.add_argument("--release",default="m50t_20261105")
    parser.add_argument("--manifest",type=Path,required=True)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument("--stage",action="store_true")
    mode.add_argument("--apply",action="store_true")
    args=parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.@:-]*",args.host):raise ValueError("Invalid SSH host")
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*",args.release):raise ValueError("Invalid release name")
    if not args.stage and not args.apply:
        manifest=dict(schema_version=1,workspace=WORKSPACE,release=args.release,files=sources())
        args.manifest.parent.mkdir(parents=True,exist_ok=True)
        args.manifest.write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf-8")
        print(json.dumps({"status":"local_plan_only_no_server_changes","files":len(manifest["files"]),
                          "bytes":sum(f["bytes"] for f in manifest["files"]),"manifest":str(args.manifest)}))
        return
    manifest=json.loads(args.manifest.read_text(encoding="utf-8"))
    if manifest.get("workspace")!=WORKSPACE or manifest.get("release")!=args.release:raise ValueError("Manifest release/root mismatch")
    if not manifest.get("files") or len({f["path"] for f in manifest["files"]})!=len(manifest["files"]):raise ValueError("Empty/duplicate manifest")
    for item in manifest["files"]:
        name=item["path"]
        if not allowed(name):raise ValueError("Disallowed research path: "+name)
        path=ROOT/name
        if path.is_symlink() or not path.resolve().is_relative_to(ROOT.resolve()):raise ValueError("Local source escapes project")
        if not path.is_file() or path.stat().st_size!=item["bytes"] or sha(path)!=item["sha256"]:
            raise ValueError("Local source changed after manifest creation: "+name)
    if args.stage:
        remote(args.host,manifest,"prepare")
        with tempfile.TemporaryDirectory(prefix="m50t-release-") as temp:
            archive=Path(temp)/"payload.tar.gz"
            with tarfile.open(archive,"w:gz") as handle:
                handle.add(args.manifest,arcname="manifest.json",recursive=False)
                for item in manifest["files"]:handle.add(ROOT/item["path"],arcname="files/"+item["path"],recursive=False)
            subprocess.run(["scp","-o","BatchMode=yes","-o","ConnectTimeout=8",str(archive),
                            f"{args.host}:{WORKSPACE}/.internal/deployments/{args.release}/payload.tar.gz"],check=True)
        remote(args.host,manifest,"verify")
    else:
        remote(args.host,manifest,"apply")


if __name__=="__main__":main()
