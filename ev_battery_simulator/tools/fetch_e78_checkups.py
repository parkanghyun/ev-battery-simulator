"""Inventory the public E78 aging study and fetch explicitly selected small files.

Default operation only lists metadata. Downloads must use exact paths discovered
in that inventory, are bounded to 100 MiB total, and preserve checksums/URLs.
"""
from __future__ import annotations
import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path, PurePosixPath
import urllib.parse
import urllib.request
from fetch_id3_aging_inventory import inventory, ROOT

TARGET = ROOT / "datasets/id3_aging"
LIMIT = 100*1024*1024


def relative_path(href, token):
    marker = "/public.php/dav/files/" + token + "/"
    decoded = urllib.parse.unquote(urllib.parse.urlparse(href).path)
    if not decoded.startswith(marker):
        raise ValueError("Unexpected public share path")
    value = decoded[len(marker):].strip("/")
    if ".." in PurePosixPath(value).parts:
        raise ValueError("Parent traversal in public metadata")
    return value


def collect(token, force=False):
    cache = TARGET / (token + "_all_inventory.json")
    if cache.exists() and not force:
        return json.loads(cache.read_text(encoding="utf-8"))
    pending = ["/"]
    visited = set()
    files = {}
    while pending:
        path = pending.pop(0)
        if path in visited:
            continue
        if len(visited) >= 60:
            raise RuntimeError("More than 60 directories; refusing unbounded crawl")
        visited.add(path)
        root_cache = TARGET / (token + "__inventory.json")
        rows = json.loads(root_cache.read_text(encoding="utf-8"))["files"] if path == "/" and root_cache.exists() and not force else inventory(token, path)
        for row in rows:
            relative = relative_path(row["href"], token)
            if row["directory"]:
                child = relative + "/" if relative else "/"
                if child not in visited and child not in pending:
                    pending.append(child)
            else:
                files[relative] = {**row, "path": relative}
        print(json.dumps({"directory": path, "entries": len(rows), "discovered_files": len(files)}, ensure_ascii=False), flush=True)
        if len(files) > 2000:
            raise RuntimeError("More than 2000 files; refusing unbounded crawl")
    data = {"share": token, "metadata_url": "https://doi.org/10.14459/2024mp" + token[1:],
            "checked_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(), "directories": sorted(visited),
            "files": sorted(files.values(), key=lambda x: x["path"])}
    TARGET.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(data, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    return data


def fetch(token, paths, files, max_bytes=LIMIT):
    by_path = {entry["path"]: entry for entry in files}
    selected = []
    for path in dict.fromkeys(paths):
        if path not in by_path:
            raise ValueError("Path was not found in the public inventory: " + path)
        selected.append(by_path[path])
    if sum(row["bytes"] for row in selected) > max_bytes:
        raise ValueError("Selected files exceed the 100 MiB download budget")
    base = (TARGET / "e78_checkups" / token).resolve()
    base.mkdir(parents=True, exist_ok=True)
    downloaded = []
    total_bytes = 0
    for row in selected:
        destination = (base / Path(*PurePosixPath(row["path"]).parts)).resolve()
        if base not in destination.parents:
            raise ValueError("Download destination escaped intended dataset folder")
        url = "https://dataserv.ub.tum.de/public.php/dav/files/" + token + "/" + urllib.parse.quote(row["path"], safe="/")
        destination.parent.mkdir(parents=True, exist_ok=True)
        sha256 = hashlib.sha256()
        sha512 = hashlib.sha512()
        size = 0
        temporary = destination.with_name(destination.name + ".part")
        try:
            request = urllib.request.Request(url, headers={"X-Requested-With": "XMLHttpRequest"})
            with urllib.request.urlopen(request, timeout=45) as response, temporary.open("wb") as output:
                announced = int(response.headers.get("Content-Length") or 0)
                if total_bytes+announced > max_bytes:
                    raise ValueError("Server file size exceeds remaining download budget")
                while True:
                    chunk = response.read(min(1024*1024, max_bytes-total_bytes-size+1))
                    if not chunk:
                        break
                    size += len(chunk)
                    if total_bytes+size > max_bytes:
                        raise ValueError("Download exceeded byte budget; partial file discarded")
                    sha256.update(chunk); sha512.update(chunk); output.write(chunk)
            if size != row["bytes"]:
                raise ValueError("Downloaded length differs from publisher inventory")
            temporary.replace(destination)
        finally:
            if temporary.exists():
                temporary.unlink()
        total_bytes += size
        record = {"path": str(destination.relative_to(ROOT)), "source_path": row["path"], "url": url,
                  "bytes": size, "sha256": sha256.hexdigest(), "sha512": sha512.hexdigest(),
                  "downloaded_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(), "license": "CC BY 4.0"}
        downloaded.append(record)
        print(json.dumps(record, ensure_ascii=False), flush=True)
    manifest = TARGET / (token + "_checkup_downloads.json")
    previous = json.loads(manifest.read_text(encoding="utf-8")) if manifest.exists() else {"share": token, "files": []}
    indexed = {entry["source_path"]: entry for entry in previous["files"]}
    indexed.update({entry["source_path"]: entry for entry in downloaded})
    previous["files"] = sorted(indexed.values(), key=lambda x: x["source_path"])
    previous["byte_budget_per_invocation"] = max_bytes
    manifest.write_text(json.dumps(previous, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    return downloaded


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--token", default="m1748915", choices=["m1748915", "m1755598"])
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--paths", nargs="*", default=[])
    args = parser.parse_args()
    data = collect(args.token, args.refresh)
    if args.paths:
        fetch(args.token, args.paths, data["files"])
    else:
        print(json.dumps({"share": args.token, "files": [{"path": row["path"], "bytes": row["bytes"]} for row in data["files"]]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
