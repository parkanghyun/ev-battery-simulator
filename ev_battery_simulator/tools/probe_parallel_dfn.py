"""Short serial/process comparison, never a cycle study or a user-history run."""
from __future__ import annotations
import argparse
from copy import deepcopy
from datetime import datetime
import json
from pathlib import Path
import sys
import time
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from evsim.config import read_config
from evsim.battery import create_pack


def run(config,workers,folder):
    c=deepcopy(config)
    c['battery'].pop('dfn_parallel_workers',None)
    if workers>1:
        c['battery']['dfn_parallel_workers']=workers
    started=time.perf_counter()
    p=create_pack(c,progress=lambda _:None)
    initialized=time.perf_counter()-started
    rows=[]
    try:
        for mode,power in [('drive',10000.),('drive',-5000.),('rest',0.)]:
            power *= c['battery']['series_groups']/108
            before=time.perf_counter()
            s=p.step_power(1,power,25,mode=mode)
            wall=time.perf_counter()-before
            state=p.state
            rows.append(dict(mode=mode,target_power_w=power,wall_s=wall,
                pack_voltage_v=state['pack_voltage_v'],pack_current_a=s['current_a'],
                actual_power_w=s['actual_power_w'],
                cells=deepcopy(state['cells']),jig=p.jig.tolist(),
                charge_ah=p.inner.charge_ah,discharge_ah=p.inner.discharge_ah,
                state_time_s=p.inner.time_s,efc=p.inner.efc))
            print(f'workers={workers} {mode} {power:g}W: {wall:.3f}s',flush=True)
        checkpoint=p.checkpoint()
        result=dict(workers=workers,initialization_s=initialized,
                    calculation_s=sum(r['wall_s'] for r in rows),
                    warm_two_intervals_s=sum(r['wall_s'] for r in rows[1:]),
                    initialization_plus_calculation_s=time.perf_counter()-started,
                    cells=len(p.inner.engines),execution_policy=p.inner.execution_policy,rows=rows)
        (folder/f'workers_{workers}.json').write_text(json.dumps(result,indent=2))
        (folder/f'checkpoint_{workers}.json').write_text(json.dumps(checkpoint))
        return result,checkpoint
    finally:
        p.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--series',type=int,default=108)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--verify-only',action='store_true',help='Check already saved probe data; do not integrate again')
    args=parser.parse_args()
    folder=args.output or ROOT/'outputs'/('parallel_probe_'+datetime.now().strftime('%Y%m%d_%H%M%S'))
    if not args.verify_only:
        folder.mkdir(parents=True,exist_ok=False)
    c=read_config(ROOT/'configs/id3_dfn.json')
    c['battery'].update(series_groups=args.series,modules=9 if args.series==108 else 1)
    # Pack-only stepping: no HistoryStore, no user battery/profile mutation.
    c['lifetime']={'enabled':True,'battery_id':'parallel_short_probe','repeat_days':1}
    print(str(folder),flush=True)
    if args.verify_only:
        a=json.loads((folder/'workers_1.json').read_text())
        b=json.loads((folder/f'workers_{args.workers}.json').read_text())
        ca=json.loads((folder/'checkpoint_1.json').read_text())
        cb=json.loads((folder/f'checkpoint_{args.workers}.json').read_text())
    else:
        a,ca=run(c,1,folder)
        b,cb=run(c,args.workers,folder)
    diffs={key:0. for key in ('pack_voltage_v','pack_current_a','temperature_c','cell_voltage_v','cell_current_a','jig_c','charge_ah','discharge_ah','efc')}
    for x,y in zip(a['rows'],b['rows']):
        for key in ('pack_voltage_v','pack_current_a','charge_ah','discharge_ah','efc'):
            diffs[key]=max(diffs[key],abs(x[key]-y[key]))
        diffs['jig_c']=max(diffs['jig_c'],float(np.max(np.abs(np.array(x['jig'])-y['jig']))))
        for key,target in [('temperature_c','temperature_c'),('voltage_v','cell_voltage_v'),('current_a','cell_current_a')]:
            diffs[target]=max(diffs[target],max(abs(u[key]-v[key]) for u,v in zip(x['cells'],y['cells'])))
        assert x['state_time_s']==y['state_time_s']
        for state in (x,y):
            # Pack voltage uses the mean voltage of each converged2P group,
            # not one branch (whose allowed1e-6V residual can accumulate).
            group_sum=sum((state['cells'][i]['voltage_v']+state['cells'][i+1]['voltage_v'])/2
                          for i in range(0,len(state['cells']),2))
            assert abs(group_sum-state['pack_voltage_v'])<1e-7
            for i in range(0,len(state['cells']),2):
                first,second=state['cells'][i:i+2]
                assert abs(first['current_a']+second['current_a']-state['pack_current_a'])<1e-9
                assert abs(first['voltage_v']-second['voltage_v'])<=1e-6
    assert max(diffs.values())<1e-7,diffs
    assert ca['identity']==cb['identity'] and ca['dfn']['signature']==cb['dfn']['signature']
    # Checkpoint compatibility across worker counts without another trajectory.
    restored=create_pack(c,progress=lambda _:None,checkpoint=cb)
    try:
        assert len(restored.inner.engines)==args.series*2
        assert abs(restored.inner.time_s-3)<1e-9
    finally:
        restored.close()
    report=dict(simulated_seconds=3,cells=a['cells'],workers=args.workers,
        max_absolute_differences=diffs,serial_calculation_s=a['calculation_s'],
        parallel_calculation_s=b['calculation_s'],
        speedup_including_worker_startup=a['calculation_s']/b['calculation_s'],
        warm_speedup=a['warm_two_intervals_s']/b['warm_two_intervals_s'],
        serial_initialization_plus_calculation_s=a['initialization_plus_calculation_s'],
        parallel_initialization_plus_calculation_s=b['initialization_plus_calculation_s'],
        circuit_balance_passed=True,checkpoint_cross_worker_restore_passed=True,
        scope='Local3-interval probe, not a cycle or guaranteed server/100-cycle speedup.')
    (folder/'comparison.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':
    main()
