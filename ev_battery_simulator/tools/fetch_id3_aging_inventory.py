"""List public TUM aging files without downloading the full 25 GB share."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
BODY = b'<d:propfind xmlns:d="DAV:"><d:prop><d:displayname/><d:resourcetype/><d:getcontentlength/><d:getlastmodified/></d:prop></d:propfind>'

def inventory(token: str, path: str = "/") -> list[dict]:
    request = urllib.request.Request(
        "https://dataserv.ub.tum.de/public.php/dav/files/" + token + "/" + urllib.parse.quote(path.lstrip("/")),
        data=BODY, headers={"X-Requested-With": "XMLHttpRequest", "Depth": "1", "Content-Type": "application/xml"}, method="PROPFIND")
    with urllib.request.urlopen(request, timeout=35) as response:
        payload = response.read(5_000_000)
    rows = []
    for response in ET.fromstring(payload).findall("{DAV:}response"):
        prop = response.find("{DAV:}propstat/{DAV:}prop")
        if prop is not None:
            rows.append({"href": response.findtext("{DAV:}href"), "name": prop.findtext("{DAV:}displayname"), "directory": prop.find("{DAV:}resourcetype/{DAV:}collection") is not None, "bytes": int(prop.findtext("{DAV:}getcontentlength") or 0), "modified": prop.findtext("{DAV:}getlastmodified")})
    return rows

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--token", default="m1748915", choices=["m1748915", "m1755598"])
    parser.add_argument("--path", default="/")
    args = parser.parse_args()
    rows = inventory(args.token, args.path)
    output = ROOT / "datasets/id3_aging" / (args.token + "_" + args.path.strip("/").replace("/", "_") + "_inventory.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"share": args.token, "path": args.path, "files": rows}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(rows, indent=2, ensure_ascii=False)); print("Saved", output)

if __name__ == "__main__":
    main()
