"""Bounded approximate-resolution experiment; never production/history.

The default is ONE 1S32P group (8 independent DFNs). --full explicitly selects
108S32P and preserves all108 separate series groups in EVERY variant. Different
DAE dimensions cannot be compared as if they were equal full internal states;
we compare pack outputs and reconstructed representative physical-cell proxies.
Six current-held1s intervals are not a drive-cycle or lifetime validation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
SCRIPT=Path(__file__).resolve()
sys.path[:0]=[str(ROOT),str(ROOT/'tools')]
from m50t_benchmark_parallel import (run_variant,configuration,source_manifest,
                                     write_json,runtime_metadata)

MEDIUM=dict(x_n=6,x_s=4,x_p=6,r_n=8,r_n_prim=8,r_n_sec=8,r_p=8)
FAST=dict(x_n=4,x_s=4,x_p=4,r_n=6,r_n_prim=6,r_n_sec=6,r_p=6)
CURRENTS=[40.,-20.,0.,160.,-80.,0.]


def expand_proxy(config,cells):
    """Map representative state to each ORIGINAL virtual physical member.

    This is a comparison of two reduction approximations, not32independent
    measurements. The same measured paired population is regenerated exactly.
    """
    from echem.m50t_population import measured_population,group_population
    cohort=json.loads((ROOT/'datasets/m50t_parallel/source/cohort.json').read_text())
    reps=config['parallel_representatives'];result=[]
    disclosures=[]
    for z in range(config['series_zones']):
        pop=measured_population(cohort,config['parallel'],config['seed']+z,
            config['initial_temperature_c'],config.get('initial_temperature_spread_c',0.))
        metadata={};groups=group_population(pop,reps,metadata=metadata)
        zone=[None]*config['parallel']
        for i,members in enumerate(groups):
            for j in members:zone[j]=cells[z*reps+i]
        assert all(s is not None for s in zone)
        result.extend(zone);disclosures.append(metadata)
    return result,disclosures


def compare(reference,candidate):
    a,b=reference['result'],candidate['result'];ca,cb=reference['config'],candidate['config']
    maxima=dict(pack_voltage_abs_v=0.,pack_voltage_relative=0.,pack_current_abs_a=0.,
        soc_abs_pp=0.,temperature_abs_c=0.,charge_abs_ah=0.,discharge_abs_ah=0.,
        physical_proxy_voltage_abs_v=0.,physical_proxy_current_abs_a=0.,
        physical_proxy_soc_abs_pp=0.,physical_proxy_temperature_abs_c=0.,
        physical_proxy_current_relative_peak=0.,energy_simulator_quadrature_relative=0.,
        charge_energy_relative=0.,discharge_energy_relative=0.,
        cell_voltage_min_abs_v=0.,cell_voltage_max_abs_v=0.,
        boundary_heat_total_abs_w=0.,boundary_heat_integral_abs_j=0.)
    reference_peak=max(abs(c['current_a']) for s in a['steps'] for c in s['state']['cells'])
    ea=eb=qa=qb=charge_a=charge_b=discharge_a=discharge_b=0.
    thermal=[]
    for sa,sb in zip(a['steps'],b['steps'],strict=True):
        x,y=sa['state'],sb['state'];assert x['time_s']==y['time_s']
        v=abs(x['pack_voltage_v']-y['pack_voltage_v'])
        maxima['pack_voltage_abs_v']=max(maxima['pack_voltage_abs_v'],v)
        maxima['pack_voltage_relative']=max(maxima['pack_voltage_relative'],v/max(abs(x['pack_voltage_v']),1e-12))
        for label,key in [('pack_current_abs_a','pack_current_a'),('soc_abs_pp','soc_reference_pct'),
                          ('charge_abs_ah','cumulative_charge_ah'),('discharge_abs_ah','cumulative_discharge_ah')]:
            maxima[label]=max(maxima[label],abs(x[key]-y[key]))
        for key in ['physical_cell_temperature_min_c','physical_cell_temperature_max_c']:
            maxima['temperature_abs_c']=max(maxima['temperature_abs_c'],abs(x[key]-y[key]))
        ewa,ewb=sa['signed_interval_energy_wh'],sb['signed_interval_energy_wh']
        ea+=abs(ewa);eb+=abs(ewb)
        charge_a+=max(-ewa,0.);charge_b+=max(-ewb,0.)
        discharge_a+=max(ewa,0.);discharge_b+=max(ewb,0.)
        ha=sa['mean_heat_to_boundary_w_total'];hb=sb['mean_heat_to_boundary_w_total']
        qa+=ha*sa['dt_s'];qb+=hb*sb['dt_s']
        maxima['boundary_heat_total_abs_w']=max(maxima['boundary_heat_total_abs_w'],abs(ha-hb))
        px,_=expand_proxy(ca,x['cells']);py,thermal=expand_proxy(cb,y['cells'])
        for key,label in [('voltage_v','physical_proxy_voltage_abs_v'),('current_a','physical_proxy_current_abs_a'),
                          ('soc_pct','physical_proxy_soc_abs_pp'),('temperature_c','physical_proxy_temperature_abs_c')]:
            maxima[label]=max(maxima[label],max(abs(s[key]-t[key]) for s,t in zip(px,py,strict=True)))
        for op,label in [(min,'cell_voltage_min_abs_v'),(max,'cell_voltage_max_abs_v')]:
            maxima[label]=max(maxima[label],abs(op(s['voltage_v'] for s in px)-op(s['voltage_v'] for s in py)))
    maxima['physical_proxy_current_relative_peak']=maxima['physical_proxy_current_abs_a']/max(reference_peak,1e-6)
    maxima['energy_simulator_quadrature_relative']=abs(ea-eb)/max(ea,1e-12)
    maxima['charge_energy_relative']=abs(charge_a-charge_b)/max(charge_a,1e-12)
    maxima['discharge_energy_relative']=abs(discharge_a-discharge_b)/max(discharge_a,1e-12)
    maxima['boundary_heat_integral_abs_j']=abs(qa-qb)
    # Screening bounds only, NOT statistical error bars or lifetime guarantees.
    bounds=dict(pack_voltage_relative=.005,soc_abs_pp=.5,temperature_abs_c=1.,
                physical_proxy_voltage_abs_v=.02,physical_proxy_current_relative_peak=.05,
                physical_proxy_soc_abs_pp=.5,physical_proxy_temperature_abs_c=1.,
                energy_simulator_quadrature_relative=.01,charge_energy_relative=.01,discharge_energy_relative=.01,
                pack_current_abs_a=1e-6,charge_abs_ah=1e-9,discharge_abs_ah=1e-9)
    passed=all(maxima[k]<=limit for k,limit in bounds.items())
    return dict(candidate=candidate['name'],screen_passed=passed,max_errors=maxima,
        screening_limits=bounds,thermal_strata_preserved=all(t['thermal_strata_preserved'] for t in thermal),
        energy_disclosure='ExistingM50TPack.mean_voltage_v is endpointvoltage; recordedmodel-quadratureWh, NOTadaptiveDFNvoltageintegral',
        thermal_mixed_groups=sum(t['mixed_thermal_groups'] for t in thermal),
        integration_speedup=a['integration_wall_seconds']/b['integration_wall_seconds'],
        total_speedup=reference['measurement']['wall_seconds']/candidate['measurement']['wall_seconds'])


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',required=True)
    p.add_argument('--full',action='store_true');p.add_argument('--max-wall-seconds',type=float,default=180.)
    p.add_argument('--include-four-representatives',action='store_true')
    p.add_argument('--temperature-spread',type=float,default=0.)
    args=p.parse_args()
    if not 1<=args.max_wall_seconds<=180:p.error('Each variant limit must be1..180s')
    if not 0<=args.temperature_spread<=5:p.error('Temperature spread must be0..5C')
    out=Path(args.output).resolve();out.mkdir(parents=True,exist_ok=False)
    sources=source_manifest();own=hashlib.sha256(SCRIPT.read_bytes()).hexdigest()
    base=configuration(True) if args.full else dict(configuration(True),series=1,modules=1,series_zones=1)
    base.update(parallel_workers=8 if args.full else 1,compile_solver=True,native_batch=True,
                initial_temperature_spread_c=args.temperature_spread)
    currents=CURRENTS[:3] if args.full else CURRENTS
    variants=[('reference',{}),('medium_mesh',dict(mesh=MEDIUM)),('fast_mesh',dict(mesh=FAST))]
    if args.include_four_representatives:variants.append(('fast_mesh_four_reps',dict(mesh=FAST,parallel_representatives=4)))
    write_json(out/'protocol.json',dict(full=args.full,base_config=base,currents_a=currents,
        dt_s=[1]*len(currents),variants=[dict(name=n,changes=c) for n,c in variants],sources=sources,
        harness_sha256=own,runtime=runtime_metadata(),
        scope='6seconds approximate-resolution screen, notrealvehicle/cycle/lifetimevalidation; preserveeveryseriesgroup',
        proxy_disclosure='Each reconstructed physicalmember sharesitsrepresentative; notindependentphysicaltruth',
        four_rep_disclosure='Weak/cold/hot singletonprotected; thermalstrata maymix; noRmaxsingletonguarantee'))
    runs=[]
    for name,changes in variants:
        assert source_manifest()==sources and hashlib.sha256(SCRIPT.read_bytes()).hexdigest()==own
        config=dict(base,**changes)
        run=run_variant(out/name,config,currents,sources,args.max_wall_seconds)
        run.update(name=name,config=config);runs.append(run)
        print(json.dumps(dict(variant=name,status=run['result']['status'],wall_s=run['measurement']['wall_seconds'],
                              integration_s=run['result'].get('integration_wall_seconds'))),flush=True)
        if run['result']['status']!='completed':break
    comparisons=[]
    if runs[0]['result']['status']=='completed':
        comparisons=[compare(runs[0],r) for r in runs[1:] if r['result']['status']=='completed']
    assessment=dict(status='completed' if len(runs)==len(variants) and all(r['result']['status']=='completed' for r in runs) else 'incomplete',
        source_hashes_unchanged=source_manifest()==sources,comparisons=comparisons,
        runs=[dict(name=r['name'],config=r['config'],measurement=r['measurement'],status=r['result']['status'],
                   integration_s=r['result'].get('integration_wall_seconds')) for r in runs],
        conclusion='Screenpass meansonlythis6sprotocol, notlongdiffusion/erroraccumulation/weakcellcutoffaccuracy')
    write_json(out/'assessment.json',assessment);print(json.dumps(assessment),flush=True)
    return 0 if assessment['status']=='completed' else 1


if __name__=='__main__':raise SystemExit(main())
