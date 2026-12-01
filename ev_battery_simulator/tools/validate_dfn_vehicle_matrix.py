"""Reproducible DFN vehicle trend experiments; never changes calibration or user history."""
from pathlib import Path
import sys,time,json,csv,traceback,hashlib
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from evsim.web_config import from_web
from evsim.config import read_config,validate_config
from evsim.simulator import run_simulation
from evsim.export import export_run,write_json,write_csv
from evsim.impact import battery_impact
OUT=ROOT/'outputs/dfn_vehicle_validation_20261103/matrix'

def request(mode='urban',temp=20,soc=60,hard=2):
    return dict(interface_version=3,driving_mode=mode,distance_km=1,speed_kph=100 if mode=='highway' else 60,
                park_time=0,park_unit='minutes',temperature_c=temp,hard_acceleration_count=0 if mode=='highway' else hard,
                hard_braking_count=0 if mode=='highway' else hard,seed=42,initial_soc_pct=soc)

def controlled_profile(hard):
    times=np.arange(121,dtype=float)
    anchors=[(0,0),(20,60),(30,60),(35,48),(95,48),(115,0),(120,0)]
    speeds=np.interp(times,*zip(*anchors))
    if hard:
        for begin in (42,70):
            mask=(times>=begin)&(times<=begin+8)
            speeds[mask]+=np.interp(times[mask]-begin,[0,2,4,6,8],[0,12,0,-12,0])
    path=OUT/'inputs'/('matched_hard.csv' if hard else 'matched_smooth.csv')
    write_csv(path,[dict(time_s=t,speed_kph=v,grade_pct=0) for t,v in zip(times,speeds)])
    return path

def configurations():
    cases={}
    for name,p in [('ui_urban_smooth',request(hard=0)),('ui_urban_hard',request()),('ui_highway_100',request(mode='highway')),
                   ('ui_cold_minus5',request(temp=-5)),('ui_hot_45',request(temp=45)),
                   ('ui_low_soc20',request(soc=20)),('ui_high_soc90',request(soc=90))]:
        cases[name]=from_web(p)
    for hard in (False,True):
        c=from_web(request(hard=0));c['phases']=[dict(name='controlled_drive',mode='drive',duration_s=120,
            ambient_temperature_c=20,profile_csv=str(controlled_profile(hard)),profile_time_mode='original',sample_period_s=1)]
        cases['matched_hard' if hard else 'matched_smooth']=c
    for name,temp,soc in [('charge_warm',20,60),('charge_cold',-5,60),('charge_high_soc',20,90)]:
        c=from_web(request(temp=temp,soc=soc));c['phases']=[dict(name='charging',mode='charge',duration_s=30,
            ambient_temperature_c=temp,charger_type='DC',charger_power_kw=50,charger_efficiency=.96,sample_period_s=5)]
        cases[name]=c
    for name,c in cases.items():
        c['scenario_id']=name
        c['battery']['dfn_resolution']='modules'
        c.pop('lifetime',None)
        validate_config(c)
    return cases

def summarize(name,r,wall):
    rows=r['observations']; first,last=rows[0],rows[-1]
    samples=np.asarray(r['cell_samples'],float);curr=np.asarray([v['pack_current_a'] for v in rows])
    controls=r['power_control_events']; events=r['drive_events'];distance=last['odometer_km']-first['odometer_km']
    net=last['cumulative_discharge_kwh']-last['cumulative_charge_kwh']
    max_kcl=float(np.max(np.abs(samples[:,:,1].reshape(len(rows),108,2).sum(axis=2)-curr[:,None])))
    max_vsum=float(max(abs(sum((samples[i,::2,0]+samples[i,1::2,0])/2)-row['pack_voltage_v']) for i,row in enumerate(rows)))
    result=dict(case=name,status=r['status'],stop_reason=r['stop_reason'],duration_s=r['duration_s'],wall_s=wall,
        distance_km=distance,average_speed_kph=distance*3600/r['duration_s'],max_speed_kph=max(row['speed_kph'] for row in rows),
        soc_start_pct=first['soc_bms_pct'],soc_end_pct=last['soc_bms_pct'],soc_used_pp=first['soc_bms_pct']-last['soc_bms_pct'],
        net_energy_kwh=net,kwh_100km=net/distance*100 if distance else None,
        peak_discharge_a=max(0,float(max(curr))),peak_charge_or_regen_a=max(0,float(-min(curr))),
        pack_voltage_min_v=min(row['pack_voltage_v'] for row in rows),pack_voltage_max_v=max(row['pack_voltage_v'] for row in rows),
        min_cell_voltage_v=float(samples[:,:,0].min()),max_cell_voltage_v=float(samples[:,:,0].max()),
        temp_start_c=first['battery_temp_max_c'],temp_end_c=last['battery_temp_max_c'],temp_max_c=float(samples[:,:,2].max()),
        max_kcl_a=max_kcl,max_pack_voltage_sum_error_v=max_vsum,
        max_power_iteration_error_w=max(abs(v['power_error_w']) for v in controls) if controls else None,
        independent_dfn_states=r['dfn_provenance']['independently_solved_cells'],represented_physical_cells=216,
        hard_acceleration_events=max([e['hard_event_id'] for e in events if e['hard_event_type']=='hard_acceleration'] or [0]),
        hard_braking_events=max([e['hard_event_id'] for e in events if e['hard_event_type']=='hard_braking'] or [0]),
        actual_requested_events=r['driving_event_summary'],impact=battery_impact(r),
        charge_ah=last['cumulative_charge_ah'],discharge_ah=last['cumulative_discharge_ah'],
        regen_current_limit_min_a=min([e['charge_current_limit_a'] for e in controls] or [0]),
        thermal_cooling_kwh=sum(e['cooling_electric_power_w']*e['interval_s']/3600000 for e in r['thermal_events']),
        note=(f"108S2P scale retained; {r['dfn_provenance']['independently_solved_cells']} independent DFN states; "
              f"resolution={r['config']['battery'].get('dfn_resolution','full')}; "
              "not a full216 cell-variation or real-vehicle validation"))
    assert np.isfinite(samples).all() and max_kcl<1e-8 and max_vsum<1e-6
    assert min(row['soc_bms_pct'] for row in rows)>=0 and max(row['soc_bms_pct'] for row in rows)<=100
    return result

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    cases=configurations();selected=sys.argv[1:] or list(cases)
    for name in selected:
        folder=OUT/name;folder.mkdir(exist_ok=True)
        done=folder/'summary.json'
        if done.exists():
            previous=json.loads(done.read_text(encoding='utf-8'))
            if previous['status']!='failed':
                print('EXISTING '+name,flush=True);continue
            done.replace(folder/'previous_validation_script_failure.json')
        c=cases[name];write_json(folder/'input_config.json',c)
        started=time.perf_counter();print('START '+name,flush=True)
        try:
            r=run_simulation(c,progress=lambda s:print(name+' '+s,flush=True))
            summary=summarize(name,r,time.perf_counter()-started)
            # export_run deliberately creates a new directory; input/receipts
            # live above it so a successful physics run is never overwritten.
            write_json(folder/'physics_summary.json',summary)
            export_run(r,folder/'run')
            write_json(done,summary);print('DONE '+json.dumps({k:summary[k] for k in ('case','status','wall_s','duration_s','kwh_100km','soc_used_pp','peak_discharge_a','temp_end_c')}) ,flush=True)
        except Exception as e:
            write_json(done,dict(case=name,status='failed',error=repr(e),traceback=traceback.format_exc(),wall_s=time.perf_counter()-started))
            print('FAILED '+name+' '+repr(e),flush=True)
    summaries=[json.loads(p.read_text(encoding='utf-8')) for p in OUT.glob('*/summary.json')]
    write_json(OUT/'matrix_summary.json',summaries)
    flat=[{k:v for k,v in row.items() if not isinstance(v,(dict,list))} for row in summaries]
    if flat:
        fields=list(dict.fromkeys(k for row in flat for k in row)); write_csv(OUT/'matrix_summary.csv',flat,fields)
    print('SUMMARY '+str(OUT/'matrix_summary.json'),flush=True)
if __name__=='__main__':main()
