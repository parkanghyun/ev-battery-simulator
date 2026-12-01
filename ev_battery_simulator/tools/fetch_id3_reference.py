"""Selective read-only download from the public TUM ID.3 measurement share."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.parse import quote, unquote, urlparse
import xml.etree.ElementTree as ET
import requests

ROOT = Path(__file__).resolve().parents[1]
BASE = "https://dataserv.ub.tum.de"
TOKEN = "m1656314"


def list_directory(path):
    response = requests.request(
        "PROPFIND", BASE+"/public.php/dav/files/"+TOKEN+"/"+quote(path.strip("/"), safe="/"),
        headers={"Depth": "1", "X-Requested-With": "XMLHttpRequest"},
        data='<?xml version="1.0"?><d:propfind xmlns:d="DAV:"><d:allprop/></d:propfind>',
        timeout=60)
    response.raise_for_status()
    root = ET.fromstring(response.content)
    results = []
    for item in root.findall("{DAV:}response"):
        href = item.findtext("{DAV:}href")
        length = item.findtext(".//{DAV:}getcontentlength")
        results.append({"href": unquote(href), "bytes": int(length) if length else None})
    return results


def download(path):
    folder = ROOT / "datasets/id3_reference"
    folder.mkdir(parents=True, exist_ok=True)
    filename = Path(path).name
    target = folder / filename
    url = BASE+"/public.php/dav/files/"+TOKEN+"/"+quote(path.strip("/"), safe="/")
    source_record=folder/(filename+".source.json")
    if target.exists() and source_record.exists():
        record=json.loads(source_record.read_text())
        if target.stat().st_size==record["bytes"] and hashlib.sha256(target.read_bytes()).hexdigest()==record["sha256"]:
            print("Verified existing:", filename, flush=True)
            return target
        raise RuntimeError("Existing file differs from its provenance record: "+str(target))
    if target.exists():
        raise RuntimeError("Unverified/incomplete file exists; inspect before retrying: "+str(target))
    partial=folder/(filename+".partial")
    digest = hashlib.sha256()
    with requests.get(url, stream=True, timeout=(20, 90)) as response:
        response.raise_for_status()
        if "text/html" in response.headers.get("Content-Type", ""):
            raise RuntimeError("Received HTML, not a measurement file")
        with partial.open("wb") as handle:
            for chunk in response.iter_content(1024*1024):
                if chunk:
                    handle.write(chunk)
                    digest.update(chunk)
    partial.replace(target)
    record = {"source_catalogue": "https://mediatum.ub.tum.de/1656314",
              "url": url, "public_share_token": TOKEN, "filename": filename,
              "sha256": digest.hexdigest(), "bytes": target.stat().st_size,
              "paper_doi": "10.1016/j.etran.2022.100167"}
    (folder / (filename+".source.json")).write_text(json.dumps(record, indent=2)+"\n", encoding="utf-8")
    print("DOWNLOADED", filename, target.stat().st_size, digest.hexdigest(), flush=True)
    return target


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--list", default=None)
    parser.add_argument("--download", default=None)
    args = parser.parse_args()
    if args.list is not None:
        print(json.dumps(list_directory(args.list), indent=2), flush=True)
    if args.download is not None:
        download(args.download)


if __name__ == "__main__":
    main()
