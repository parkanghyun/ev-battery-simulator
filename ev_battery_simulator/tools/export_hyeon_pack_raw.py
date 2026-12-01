"""Project completed pack cycles onto the team's six raw-input columns.

This converts a file contract, not cell chemistry, features, weights or labels.
Source data is never changed. Extra timing/identity context stays in a sidecar.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import re

FIELDS=['vehicle_id','cycle_id','timestamp_s','voltage_v','current_a','temperature_c']
CONTEXT=['output_row','vehicle_id','cycle_id','timestamp_s','interval_s','mode','cycle_stage','origin_pack_id','battery_id']


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda:handle.read(4*1024*1024),b''):h.update(block)
    return h.hexdigest()


def number(value,name):
    try:n=float(value)
    except (TypeError,ValueError):raise ValueError(f'Invalid {name}: {value!r}') from None
    if not math.isfinite(n):raise ValueError(f'Nonfinite {name}')
    return n


def cycle(value):
    n=number(value,'cycle_id')
    if int(n)!=n:raise ValueError('cycle_id must be integral')
    return int(n)


def identity(row,explicit):
    source=(row.get('vehicle_id') or '').strip()
    if explicit and source and source!=explicit:raise ValueError('Explicit vehicle_id conflicts with source')
    result=source or explicit
    if not result:raise ValueError('Single-vehicle source needs --vehicle-id; do not infer a vehicle from a cell ID')
    return result


def export_pack_raw(team_data,output,*,vehicle_id=None,temperature='module_mean',current_sign='discharge_positive'):
    team_data,output=Path(team_data).resolve(),Path(output).resolve()
    if temperature not in ('module_mean','maximum','minimum'):raise ValueError('Unknown pack temperature definition')
    if current_sign not in ('discharge_positive','charge_positive'):raise ValueError('Unknown current convention')
    if vehicle_id is not None:
        if not isinstance(vehicle_id,str) or not vehicle_id.strip():raise ValueError('Empty vehicle_id')
        vehicle_id=vehicle_id.strip()
    source=team_data/'obd_timeseries.csv';summary=team_data/'cycle_summary.csv'
    if not source.is_file() or not summary.is_file():raise ValueError('Need cycling obd_timeseries.csv and cycle_summary.csv; never invent a cycle for ordinary driving')
    if output.exists():raise FileExistsError('Output must be a new folder')
    completed={}
    with summary.open(encoding='utf-8-sig',newline='') as handle:
        reader=csv.DictReader(handle)
        if not {'cycle_id','status','start_timestamp_s','end_timestamp_s'}<=set(reader.fieldnames or []):raise ValueError('Incomplete cycle summary schema')
        for row in reader:
            cid=cycle(row['cycle_id'])
            if cid<=0 or row['status']!='completed':continue
            key=(identity(row,vehicle_id),cid)
            if key in completed:raise ValueError('Duplicate completed vehicle/cycle identity')
            start=number(row['start_timestamp_s'],'cycle start');end=number(row['end_timestamp_s'],'cycle end')
            if start<0 or end<=start:raise ValueError('Invalid completed cycle time range')
            completed[key]=(start,end)
    if not completed:raise ValueError('No completed positive cycle; preparation and incomplete attempts are excluded')
    with source.open(encoding='utf-8-sig',newline='') as handle:
        columns=csv.DictReader(handle).fieldnames or []
    if not {'timestamp_s','cycle_id','pack_voltage_v','pack_current_a','interval_s'}<=set(columns):raise ValueError('Source must be pack cycling observations, not cell_vit or an ordinary drive')
    temp_columns=sorted(k for k in columns if re.fullmatch(r'module_\d+_temperature_c',k)) if temperature=='module_mean' else [
        'battery_temp_max_c' if temperature=='maximum' else 'battery_temp_min_c']
    if not temp_columns or not set(temp_columns)<=set(columns):raise ValueError('Required temperature sensors unavailable; no midpoint-of-extremes fallback')
    output.mkdir(parents=True,exist_ok=False)
    raw_temp=output/'.raw_input.csv.tmp';context_temp=output/'.raw_input.context.csv.tmp'
    seen={};last_by_vehicle={};source_origins=set();batteries=set();count=0;excluded=0
    try:
        with source.open(encoding='utf-8-sig',newline='') as inp,raw_temp.open('w',encoding='utf-8-sig',newline='') as out,context_temp.open('w',encoding='utf-8-sig',newline='') as context:
            reader=csv.DictReader(inp);writer=csv.DictWriter(out,fieldnames=FIELDS);writer.writeheader()
            cw=csv.DictWriter(context,fieldnames=CONTEXT);cw.writeheader()
            for row in reader:
                vid=identity(row,vehicle_id);cid=cycle(row['cycle_id']);key=(vid,cid)
                if key not in completed:excluded+=1;continue
                t=number(row['timestamp_s'],'timestamp_s');dt=number(row['interval_s'],'interval_s')
                v=number(row['pack_voltage_v'],'pack voltage');i=number(row['pack_current_a'],'pack current')
                temperatures=[number(row[k],k) for k in temp_columns];temp=sum(temperatures)/len(temperatures)
                if t<0 or dt<0 or v<=0 or temp<=-273.15:raise ValueError('Invalid physical observation')
                if key in seen:
                    previous=seen[key]['last']
                    if t<=previous or abs(t-previous-dt)>1e-5:raise ValueError('Duplicate/backward time or interval mismatch within cycle')
                elif dt!=0:raise ValueError('Completed cycle needs its original zero-interval initial boundary')
                if t<last_by_vehicle.get(vid,-math.inf):raise ValueError('Vehicle clock moved backwards')
                if not completed[key][0]-1e-5<=t<=completed[key][1]+1e-5:raise ValueError('Observation outside declared cycle')
                stats=seen.setdefault(key,{'first':t,'last':t,'rows':0});stats['last']=t;stats['rows']+=1;last_by_vehicle[vid]=t
                count+=1
                writer.writerow(dict(vehicle_id=vid,cycle_id=cid,timestamp_s=row['timestamp_s'],voltage_v=row['pack_voltage_v'],
                    current_a=row['pack_current_a'] if current_sign=='discharge_positive' else format(-i,'.17g'),temperature_c=format(temp,'.17g')))
                cw.writerow(dict(output_row=count,vehicle_id=vid,cycle_id=cid,**{k:row.get(k,'') for k in CONTEXT[3:]}))
                if row.get('origin_pack_id'):source_origins.add(row['origin_pack_id'])
                if row.get('battery_id'):batteries.add(row['battery_id'])
        if set(seen)!=set(completed):raise ValueError('A declared completed cycle has no observations')
        for key,stats in seen.items():
            start,end=completed[key]
            if abs(start-stats['first'])>1e-5 or abs(end-stats['last'])>1e-5:raise ValueError('Completed cycle observation is truncated')
        metadata_file=team_data/'metadata.json';public=json.loads(metadata_file.read_text(encoding='utf-8-sig')) if metadata_file.exists() else {}
        metadata={'schema':'hyeon_pack_raw_six_columns_v1','columns':FIELDS,'basis':'whole_pack',
            'conversion_scope':'column projection and declared temperature/sign conversion only; not verified preprocessor or model compatibility',
            'time_unit':'seconds','timestamp_basis':'original battery elapsed time; not reset per cycle or converted to minutes',
            'current_sign':current_sign,'source_current_sign':'positive discharge, negative external charge/regeneration',
            'voltage':'original pack terminal voltage; no division by series groups',
            'current':'original pack terminal current (or explicit sign inversion); no division by parallel branches',
            'temperature_definition':temperature,'temperature_columns':temp_columns,
            'temperature_note':'module_mean is arithmetic mean of available module sensor channels, not a measured unique pack temperature',
            'cycle_id':'original positive completed attempt ID; no renumbering and no fabricated cycle',
            'cycles':[dict(vehicle_id=k[0],cycle_id=k[1],**s) for k,s in seen.items()],
            'rows':count,'excluded_preparation_or_noncompleted_rows':excluded,
            'source_files':{str(source):sha(source),str(summary):sha(summary)},
            'source_model':public.get('model'),'source_independent_DFN_states':public.get('independent_pybamm_models'),
            'source_origin_pack_ids':sorted(source_origins),'source_battery_ids':sorted(batteries),
            'row_context_file':'raw_input.context.csv','row_context_note':'Preserves phase and interval metadata excluded by the requested six-column schema. Right-end held-current integration differs from trapezoidal endpoint interpolation.',
            'features_generated':False,'RUL_labels_generated':False,'preprocessor_code_executed':False}
        raw_temp.replace(output/'raw_input.csv');context_temp.replace(output/'raw_input.context.csv')
        metadata['output_sha256']=sha(output/'raw_input.csv')
        (output/'raw_input.metadata.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        return metadata
    finally:
        raw_temp.unlink(missing_ok=True);context_temp.unlink(missing_ok=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--team-data',required=True,type=Path);p.add_argument('--output',required=True,type=Path)
    p.add_argument('--vehicle-id');p.add_argument('--temperature',choices=['module_mean','maximum','minimum'],default='module_mean')
    p.add_argument('--current-sign',choices=['discharge_positive','charge_positive'],default='discharge_positive')
    a=p.parse_args();m=export_pack_raw(a.team_data,a.output,vehicle_id=a.vehicle_id,temperature=a.temperature,current_sign=a.current_sign)
    print(json.dumps({'rows':m['rows'],'completed_cycles':len(m['cycles']),'basis':m['basis'],'temperature':m['temperature_definition'],'current_sign':m['current_sign'],'output':str(a.output/'raw_input.csv')},ensure_ascii=False))


if __name__=='__main__':main()
