"""Retrieve public ID.3 24-cell scattering records and derive paired factors.

The physical measurements are kept intact. Relative factors are centered on
the measured cohort, preserving the independently calibrated 78 Ah/HPPC means.
"""
from pathlib import Path
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import re
import sys
from urllib.parse import quote
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
import requests
from scipy.io import loadmat
from scipy.signal import find_peaks

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"datasets/id3_variation"
BASE="https://dataserv.ub.tum.de"
PREFIX="/public.php/dav/files/m1656314/Data/02_Battery/"
CATALOG="https://mediatum.ub.tum.de/1656314"
PAPER="https://doi.org/10.1016/j.etran.2022.100167"


def write_json(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")


def listing(folder):
    dest=OUT/(folder+"_catalog.json")
    if dest.exists():
        return json.loads(dest.read_text(encoding="utf-8"))
    r=requests.request("PROPFIND",BASE+PREFIX+folder+"/",
        headers={"Depth":"1","X-Requested-With":"XMLHttpRequest"},
        data='<?xml version="1.0"?><d:propfind xmlns:d="DAV:"><d:allprop/></d:propfind>',
        timeout=60)
    r.raise_for_status()
    rows=[dict(href=x.findtext("{DAV:}href"),
        bytes=int(x.findtext(".//{DAV:}getcontentlength")) if x.findtext(".//{DAV:}getcontentlength") else None)
        for x in ET.fromstring(r.content).findall("{DAV:}response")]
    write_json(dest,rows)
    return rows


def retrieve(record):
    name=record["href"].split("/")[-1]
    target=OUT/name
    source=OUT/(name+".source.json")
    if target.exists() and source.exists():
        meta=json.loads(source.read_text(encoding="utf-8"))
        if hashlib.sha256(target.read_bytes()).hexdigest()!=meta["sha256"]:
            raise ValueError("Source hash mismatch: "+name)
        return name
    url=BASE+quote(record["href"],safe="/")
    r=requests.get(url,timeout=(20,120))
    r.raise_for_status()
    if r.headers.get("Content-Type","").startswith("text/html"):
        raise ValueError("Received HTML: "+name)
    if record["bytes"] is not None and len(r.content)!=record["bytes"]:
        raise ValueError("Unexpected file size: "+name)
    target.write_bytes(r.content)
    write_json(source,dict(url=url,source_catalogue=CATALOG,paper_doi=PAPER,
        bytes=len(r.content),sha256=hashlib.sha256(r.content).hexdigest(),
        downloaded_at_utc=datetime.now(timezone.utc).isoformat()))
    return name


def download_all():
    records=[x for x in listing("03_Scattering") if x["href"].endswith(".csv")]
    records += [x for x in listing("05_EIS")
                if x["href"].endswith(".mat") and re.search(r"_A\d+_",x["href"])]
    with ThreadPoolExecutor(max_workers=6) as pool:
        futures=[pool.submit(retrieve,x) for x in records]
        for i,f in enumerate(as_completed(futures),1):
            print(f"Downloaded/verified {i}/{len(futures)} {f.result()}",flush=True)


def derive_eis(path):
    data=loadmat(path,simplify_cells=True)
    e=data["Impedance"]
    real=np.asarray(e["RealOhm"],dtype=float)
    imag=np.asarray(e["ImaginaryOhm"],dtype=float)
    freq=np.asarray(e["FrequencyHz"],dtype=float)
    crossings=np.flatnonzero((imag[:-1]>=0)&(imag[1:]<0))
    if len(crossings)!=1:
        raise ValueError("Expected one inductive-to-capacitive crossing: "+path.name)
    i=int(crossings[0])
    frac=-imag[i]/(imag[i+1]-imag[i])
    r0=float(real[i]+frac*(real[i+1]-real[i]))
    # Rct: Nyquist valley following the first charge-transfer arc, as a feature
    # extraction convention; it is not a fitted DC Thevenin resistance.
    peaks,_=find_peaks(imag)
    candidates=[j for j in peaks if .05<=freq[j]<=10 and j>i]
    if not candidates:
        raise ValueError("No post-arc Nyquist valley: "+path.name)
    j=min(candidates,key=lambda k:-imag[k])
    return dict(eis_rohm_ohm=r0,eis_rct_ohm=float(real[j]-r0),
        eis_soc=float(data["SOC"]),eis_temperature_c=float(data["T"]),
        eis_ocp_v=float(data["OCP"]),eis_source_file=path.relative_to(ROOT).as_posix())


def build():
    cells=[]
    for p in sorted(OUT.glob("*_cap_scattering_A*_20deg.csv"),
                    key=lambda x:int(re.search(r"_A(\d+)_",x.name)[1])):
        sample=int(re.search(r"_A(\d+)_",p.name)[1])
        d=pd.read_csv(p)
        # The public file's cap_dc is integrated coulombs, not ampere-hours.
        # Independently compare to the long negative-current capacity step.
        capacity=float(d["cap_dc"].max()/3600)
        full=d.loc[d["Command"].eq("Discharge")].groupby("Line")["AhStep"].agg(["min","max"])
        step_capacity=float((full["max"]-full["min"]).max())
        if not 75<capacity<83 or abs(capacity-step_capacity)>.02:
            raise ValueError("Capacity extraction failed: "+p.name)
        row=dict(source_cell_id=f"A{sample}",source_cell_position=sample,
            capacity_ah=capacity,capacity_check_full_discharge_ah=step_capacity,
            capacity_source_file=p.relative_to(ROOT).as_posix(),
            capacity_temperature_c=20)
        eis=OUT/f"VW_78Ah_EIS_A{sample}_20deg.mat"
        if eis.exists():
            row.update(derive_eis(eis))
            row["resistance_source"]="paired_measured_eis_feature"
        else:
            row["resistance_source"]="cohort_mean_imputation_missing_eis"
        cells.append(row)
    if len(cells)!=24:
        raise ValueError(f"Need all 24 measured capacity records, found {len(cells)}")
    capacity_mean=float(np.mean([x["capacity_ah"] for x in cells]))
    measured=[x for x in cells if "eis_rohm_ohm" in x]
    r0mean=float(np.mean([x["eis_rohm_ohm"] for x in measured]))
    rctmean=float(np.mean([x["eis_rct_ohm"] for x in measured]))
    for x in cells:
        x["capacity_factor"]=x["capacity_ah"]/capacity_mean
        x["r0_factor"]=x.get("eis_rohm_ohm",r0mean)/r0mean
        x["r1_factor"]=x.get("eis_rct_ohm",rctmean)/rctmean
        # R2 scattering has no matching measurement; keep its fitted mean.
        x["r2_factor"]=1.
        x["initial_soc_offset_pct"]=0.
        x["initial_temperature_offset_c"]=0.
    caps=np.array([x["capacity_ah"] for x in cells])
    r0=np.array([x["eis_rohm_ohm"] for x in measured])
    rct=np.array([x["eis_rct_ohm"] for x in measured])
    summary=dict(capacity_count=24,paired_eis_count=len(measured),
        capacity_mean_ah=capacity_mean,capacity_std_ah=float(caps.std(ddof=1)),
        capacity_population_std_ah=float(caps.std(ddof=0)),
        capacity_min_ah=float(caps.min()),capacity_max_ah=float(caps.max()),
        eis_rohm_mean_ohm=r0mean,eis_rohm_std_ohm=float(r0.std(ddof=1)),
        eis_rohm_population_std_ohm=float(r0.std(ddof=0)),
        eis_rct_mean_ohm=rctmean,eis_rct_std_ohm=float(rct.std(ddof=1)),
        eis_rct_population_std_ohm=float(rct.std(ddof=0)),
        empirical_capacity_rohm_correlation=float(np.corrcoef(
            [x["capacity_ah"] for x in measured],r0)[0,1]),
        empirical_capacity_rct_correlation=float(np.corrcoef(
            [x["capacity_ah"] for x in measured],rct)[0,1]),
        missing_eis_cell_ids=[x["source_cell_id"] for x in cells if "eis_rohm_ohm" not in x])
    used_paths=[ROOT/x["capacity_source_file"] for x in cells]
    used_paths += [ROOT/x["eis_source_file"] for x in measured]
    evidence=dict(schema_version=1,sources=[CATALOG,PAPER],
        raw_sources=[dict(file=p.relative_to(ROOT).as_posix(),
            **json.loads((OUT/(p.name+".source.json")).read_text(encoding="utf-8")))
            for p in used_paths],
        evidence_type="paired_public_cell_measurements_with_explicit_missing_eis_imputation",
        measured_summary=summary,published_summary=dict(sample_count=24,
            capacity_mean_ah=78.96,capacity_std_ah=.3446,
            rohm_mean_ohm=.001051,rohm_std_ohm=.0000283,
            rct_mean_ohm=.000341,rct_std_ohm=.0000180),
        sampling=dict(method="seeded_module_permutations_of_measured_24_cell_cohort",
            per_module_cells=24,
            mean_policy="Relative measured factors centered on cohort; preserve configured nominal78Ah and HPPC maps",
            correlation_policy="Preserve paired capacity/EIS factors when available; missing EIS factors exactly1"),
        application=dict(capacity="configured nominal cell Ah times capacity_factor",
            r0="existing HPPC R0 map times r0_factor; EIS absolute values not substituted",
            r1="existing HPPC R1 map times r1_factor; preserve tau1 by inverse C1 scaling",
            r2="No identified paired slow-branch spread; factor1",
            initial_soc="No identified cellwise SOC offsets; all start at configured SOC",
            initial_temperature="No invented measured thermal offsets; thermal trajectories diverge through electrical loss"),
        limitations=[
            "24 cells from one removed module, not nine independent measured modules or a fleet population.",
            "EIS is at20C and50%SOC; transfer of its relative scatter to DC HPPC R0/R1 is an explicit modeling approximation.",
            "Missing EIS cells use measured-cohort mean factors, explicitly flagged.",
            "Repeated/permuted cells form a synthetic pack; physical source IDs are not claimed as216 separately measured cells.",
            "No per-cell OCV hysteresis, self-discharge, thermal-property or initial SOC scatter is measured by these records.",
            "Reported empirical std uses ddof1; published rounded statistics/feature extraction may differ."
        ],cells=cells,
        capacity=dict(mean_ah=capacity_mean,std_ah=float(caps.std(ddof=1))),
        r0=dict(mean_mohm=r0mean*1000,std_mohm=float(r0.std(ddof=1))*1000),
        r1=dict(mean_mohm=rctmean*1000,std_mohm=float(rct.std(ddof=1))*1000),
        empirical_cells=[dict(cell_id=x["source_cell_id"],
            capacity_ah=x["capacity_ah"],
            r0_ohm=x.get("eis_rohm_ohm",r0mean),
            r1_ohm=x.get("eis_rct_ohm",rctmean),
            capacity_factor=x["capacity_factor"],r0_factor=x["r0_factor"],r1_factor=x["r1_factor"],
            resistance_source=x["resistance_source"]) for x in cells])
    write_json(ROOT/"calibration/id3_cell_variation.json",evidence)
    write_json(OUT/"derived_cell_features.json",evidence)
    print(json.dumps(summary,indent=2),flush=True)
    return evidence


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--download",action="store_true")
    args=p.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    if args.download:download_all()
    build()
