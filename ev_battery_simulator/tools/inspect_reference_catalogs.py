"""Read public ID.3 calibration catalogues; never execute remote code."""
from html.parser import HTMLParser
import json
from pathlib import Path
import requests

ROOT = Path(__file__).resolve().parents[1]


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []
        self.href = None
        self.label = ""

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            self.href = dict(attrs).get("href")
            self.label = ""

    def handle_data(self, data):
        if self.href:
            self.label += data

    def handle_endtag(self, tag):
        if tag == "a" and self.href:
            self.links.append({"href": self.href, "label": self.label.strip()})
            self.href = None


def main():
    out = ROOT / "datasets/reference_catalogs"
    out.mkdir(parents=True, exist_ok=True)
    for node in ("1656314", "1656313"):
        url = "https://mediatum.ub.tum.de/"+node
        response = requests.get(url, timeout=60)
        response.raise_for_status()
        parser = Links()
        parser.feed(response.text)
        selected = [link for link in parser.links if
                    any(word in (link["href"]+" "+link["label"]).lower()
                        for word in ("download", ".zip", ".mat", ".csv", ".txt", "readme", "/doc/"))]
        (out / f"mediatum_{node}.json").write_text(
            json.dumps({"source": url, "links": selected}, indent=2, ensure_ascii=False), encoding="utf-8")
        print(node, json.dumps(selected, ensure_ascii=False), flush=True)
    api = "https://api.github.com/repos/TUMFTM/TruckBatteryDesign/git/trees/main?recursive=1"
    response = requests.get(api, timeout=60)
    if response.status_code == 404:
        api = api.replace("/main?", "/master?")
        response = requests.get(api, timeout=60)
    response.raise_for_status()
    obj = response.json()
    selected = [v for v in obj.get("tree", [])
                if any(w in v["path"].lower() for w in ("electric", "thermal", "parametrization", "readme"))]
    (out / "truck_battery_reference.json").write_text(
        json.dumps({"source": api, "sha": obj.get("sha"), "files": selected}, indent=2), encoding="utf-8")
    print("TRUCK REFERENCE", json.dumps(selected), flush=True)


if __name__ == "__main__":
    main()
