"""Independent short-pulse check of the effective capacity/resistance mapping.

No fitting, no changes to pack/engine/source/aging parameters, no long life run.
The source DCIR is a 20s, nominal SOC50, 1C charging pulse. This tool checks
whether the proposed area/contact transformation actually reproduces its ratio;
it does not assume R grows exactly as inverse area.
"""
from __future__ import annotations
import json
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from echem.e78_parameters import build_e78_candidate,apply_e78_dynamic_fit
from echem.engine import DFNCellEngine


def main():
    p,i,_=apply_e78_dynamic_fit(*build_e78_candidate())
    engine=DFNCellEngine(p,identity=i,options={'SEI':'none','lithium plating':'none'},
        empirical_aging=True,initial_soc=.5,initial_temperature_c=20.,
        mesh={'x_n':10,'x_s':8,'x_p':10,'r_n':12,'r_p':12})
    initial=engine.state
    current=-78.;duration=20.
    def resistance(q,extra):
        candidate=engine.preview_step(duration,current,20.,capacity_retention=q,extra_resistance_ohm=extra)
        s=engine.preview_state(candidate)
        return (initial['voltage_v']-s['voltage_v'])/current,s
    baseline,_=resistance(1.,0.)
    model=json.loads((ROOT/'datasets/e78_aging_model.json').read_text(encoding='utf8'))
    rows=[]
    for name,profile in model['profiles'].items():
        c=profile['curve']
        for fraction in (0.,.25,.5,.75,1.):
            efc=c['discharge_efc'][-1]*fraction
            q=float(np.interp(efc,c['discharge_efc'],c['capacity_ratio']))
            r=float(np.interp(efc,c['discharge_efc'],c['resistance_ratio']))
            extra=.0018*max(0.,r-1/q)
            observed,s=resistance(q,extra)
            observed_ratio=observed/baseline
            rows.append({'profile':name,'source_efc':efc,'capacity_ratio_input':q,
                'measured_target_resistance_ratio':r,'extra_contact_ohm_input':extra,
                'realized_DFN_resistance_ohm':observed,'realized_DFN_ratio':observed_ratio,
                'relative_target_error_pct':100*(observed_ratio/r-1),
                'baseline_1_over_q_approximation_overshoots_target':1/q>r+1e-9,
                'end_voltage_v':s['voltage_v'],'end_temperature_c':s['temperature_c']})
    if engine.state!=initial:
        raise AssertionError('Read-only previews changed accepted DFN state')
    report={'status':'independent_numerical_mapping_audit_not_parameter_fit',
        'protocol':'20C, initial nominal SOC50, 20s charge -78A, homogeneous candidate',
        'baseline_DFN_DCIR_ohm':baseline,'mapping_reference_resistance_assumption_ohm':.0018,
        'parameter_sha256':i['parameter_sha256'],'records':rows,
        'max_abs_relative_target_error_pct':max(abs(r['relative_target_error_pct']) for r in rows),
        'accepted_state_unchanged':True,
        'interpretation':'Differences demonstrate that an inverse-area algebraic correction is not a calibrated aged-DFN DCIR mapping. Source fixture-contact incidents must not be presented as intrinsic material aging.'}
    out=ROOT/'outputs/empirical_mapping_audit';out.mkdir(exist_ok=True)
    (out/'audit.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf8')
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
