"""Package the two sibling DFN projects, without local histories or outputs."""
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def main():
    spec = importlib.util.spec_from_file_location("portable", ROOT / "tools/package_calibrated.py")
    portable = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(portable)
    paths = [ROOT / p for p in portable.package_files(ROOT)]
    echem = ROOT.parent / "ev_battery_electrochemical"
    for section in ("echem", "configs", "calibration", "docs", "tests", "tools"):
        for path in (echem / section).rglob("*"):
            if (path.is_file() and not path.is_symlink()
                    and "__pycache__" not in path.parts
                    and path.suffix in {".py", ".json", ".md", ".txt", ".sha512"}):
                paths.append(path)
    paths += [echem / name for name in ("README.md", "requirements.txt", "run_dfn.py",
        "datasets/e78_aging_model.json",
        "datasets/id3_reference/VW_78Ah_1964_pOCV_C40_20deg.csv",
        "datasets/id3_reference/VW_78Ah_1964_pOCV_C40_20deg.csv.source.json")]
    paths = sorted(set(paths))
    records = []
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    target = ROOT / "outputs" / ("cloud_deploy_" + stamp)
    target.mkdir(parents=True, exist_ok=False)
    bundle = target / "battery-dfn.zip"
    with zipfile.ZipFile(bundle, "x", zipfile.ZIP_DEFLATED) as archive:
        for path in paths:
            relative = path.relative_to(ROOT.parent).as_posix()
            data = path.read_bytes()
            archive.writestr(relative, data)
            records.append(dict(path=relative, bytes=len(data), sha256=hashlib.sha256(data).hexdigest()))
        manifest = dict(created_utc=stamp, files=records,
            excluded="Local histories, outputs, runs, backups, Windows environments and bulk raw datasets.",
            purpose="Fresh DFN deployment, not migration of an existing experiment checkpoint.")
        archive.writestr("CLOUD_MANIFEST.json", json.dumps(manifest, ensure_ascii=False, indent=2))
    with zipfile.ZipFile(bundle) as archive:
        assert archive.testzip() is None
        assert not any(part in {"history", "outputs", "runs", "backups", ".venv"}
                       for name in archive.namelist() for part in Path(name).parts)
    (target / "receipt.json").write_text(json.dumps(dict(bundle=str(bundle), files=len(paths),
        bytes=bundle.stat().st_size, sha256=hashlib.sha256(bundle.read_bytes()).hexdigest()), indent=2), encoding="utf-8")
    print((target / "receipt.json").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
