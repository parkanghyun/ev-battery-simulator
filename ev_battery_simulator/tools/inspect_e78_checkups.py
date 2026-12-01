"""Reproducible, read-only comparison of two downloaded ID.3 E78 checkups."""
from pathlib import Path
import csv
from datetime import datetime
import hashlib
import json
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/"datasets/id3_aging/e78_checkups/m1748915"


def inspect(path):
    publisher={}
    for line in (BASE/"checksums.sha512").read_text().splitlines():
        digest,name=line.split(maxsplit=1)
        publisher[name.lstrip("*")]=digest
    relative=path.relative_to(BASE).as_posix()
    digest=hashlib.sha512(path.read_bytes()).hexdigest()
    if publisher.get(relative)!=digest:
        raise ValueError("Publisher checksum mismatch: "+relative)
    metadata=[]
    segments=[]
    current=None
    with path.open(encoding="latin1",newline="") as handle:
        for line in handle:
            if line.startswith("~Time"):
                headers=line.strip().lstrip("~").split("\t")
                break
            metadata.append(line.strip())
        for values in csv.reader(handle,delimiter="\t"):
            if len(values)!=len(headers):
                continue
            row=dict(zip(headers,values))
            key=(int(row["Line"]),row["Command"].lower())
            if current is None or current["key"]!=key:
                if current:
                    segments.append(current)
                current={"key":key,"t":[],"u":[],"i":[],"temperature":[],"ah":[]}
            current["t"].append(float(row["t-Step[s]"]))
            current["u"].append(float(row["U[V]"]))
            current["i"].append(float(row["I[A]"]))
            current["temperature"].append(float(row["T1[°C]"]))
            current["ah"].append(float(row["Ah-Step"]))
        if current:
            segments.append(current)
    discharge=next(s for s in segments if s["key"]==(5,"discharge"))
    low_rate=next(s for s in segments if s["key"]==(11,"discharge"))
    pulses=[]
    for line,kind,nominal_soc in ((43,"discharge",90),(59,"discharge",50),(61,"charge",50),(74,"charge",10)):
        s=next(s for s in segments if s["key"]==(line,kind))
        voltage=np.interp(10,s["t"],s["u"])
        current_a=np.interp(10,s["t"],s["i"])
        resistance=abs((voltage-s["u"][0])/(current_a-s["i"][0]))
        pulses.append(dict(protocol_line=line,command=kind,nominal_soc_pct=nominal_soc,
            pulse_horizon_s=10,dc_resistance_ohm=float(resistance),
            mean_temperature_c=float(np.mean(s["temperature"])),
            baseline_voltage_v=s["u"][0],baseline_current_a=s["i"][0],
            pulse_voltage_10s_v=float(voltage),pulse_current_10s_a=float(current_a)))
    start=next(line.split(": ",1)[1] for line in metadata if line.startswith("~Start of Test"))
    return dict(source_path=relative,source_sha512_verified=True,sha512=digest,
        start_time_local_unspecified=start,capacity_discharge_line5_ah=abs(discharge["ah"][-1]),
        capacity_discharge_line11_ah=abs(low_rate["ah"][-1]),
        line5_mean_temperature_c=float(np.mean(discharge["temperature"])),
        line5_median_current_a=float(np.median(discharge["i"])),pulses=pulses)


def main():
    records=[inspect(BASE/"highway_scenario"/f"Aging_highway_CU_{n}.txt") for n in (0,17)]
    a,b=records
    age=(datetime.strptime(b["start_time_local_unspecified"],"%d.%m.%Y %H:%M:%S")
         -datetime.strptime(a["start_time_local_unspecified"],"%d.%m.%Y %H:%M:%S")).total_seconds()/86400
    comparison=dict(elapsed_calendar_days=age,
        capacity_retention_line5_pct=100*b["capacity_discharge_line5_ah"]/a["capacity_discharge_line5_ah"],
        capacity_retention_line11_pct=100*b["capacity_discharge_line11_ah"]/a["capacity_discharge_line11_ah"],
        dc_resistance_ratios={str(y["protocol_line"]):y["dc_resistance_ohm"]/x["dc_resistance_ohm"]
            for x,y in zip(a["pulses"],b["pulses"])})
    result=dict(source="https://doi.org/10.14459/2024mp1748915",license="CC BY 4.0",
        measurements=records,comparison=comparison,
        interpretation="Two measured checkups from one highway-aging cell; not a fleet mean or a fitted lifetime model.",
        limitations=["CU17 is not the final available checkup.",
            "Calendar and cycle contributions cannot be separated using only these two checkups.",
            "Pulse ratios use nominal protocol SOC points; they are DCIR at 10s, not separately measured R0/R1/R2.",
            "The transferred Kokam model has not been refitted using these points."])
    target=ROOT/"datasets/id3_aging/e78_checkup_comparison.json"
    target.write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps(comparison,ensure_ascii=False))
    print(target)


if __name__=="__main__":
    main()
