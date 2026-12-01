"""Fit limited effective DFN transport scales to real E78 HPPC pulses.

This does not identify microscopic parameters uniquely. Training is confined to
20 C +/-0.5 C pulses at SOC20/50/80. Other SOCs, larger currents and temperature
files remain held out. Pulse overpotential is referenced to the measured
pre-pulse voltage; absolute-voltage error is reported separately, without offset
fitting. No downloaded code is executed and legacy files are read only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import pybamm
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from echem.e78_parameters import build_e78_candidate

TIMES = np.array([0.2, 0.5, 1., 2., 5., 10., 20., 29.9])
NAMES = ('reaction_scale', 'electrolyte_conductivity_scale', 'solid_diffusivity_scale', 'contact_resistance_ohm')
LOWER = np.array([0.05, 0.1, 0.01, 0.0])
UPPER = np.array([20.0, 10.0, 100.0, 0.003])


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def pulse_data(legacy, temperatures):
    pulses, sources = [], []
    for temp, number in ((0, '1828'), (20, '1794'), (40, '1856')):
        if temp not in temperatures:
            continue
        path = legacy / 'datasets/id3_reference' / f'VW_78Ah_{number}_HPPC_3C_9steps_{temp}deg.csv'
        source = json.loads(Path(str(path) + '.source.json').read_text(encoding='utf8'))
        actual = sha(path)
        if actual != source['sha256'] or path.stat().st_size != source['bytes']:
            raise ValueError(f'Raw HPPC checksum/length mismatch: {path.name}')
        sources.append({**source, 'verified_sha256': actual})
        d = pd.read_csv(path, usecols=['Timeh','Line','UV','IA','CycCount','T1C','T2C'])
        for cycle in range(1, 10):
            for line in (32,37,42,47,52,57):
                x = d[(d.Line == line) & (d.CycCount == cycle)]
                if len(x) < 20:
                    continue
                t = (x.Timeh.to_numpy()-x.Timeh.iloc[0])*3600
                current = -x.IA.to_numpy()  # PyBaMM: positive discharging
                voltage = x.UV.to_numpy()
                settled = (t>=0.2) & (t<=29.9)
                if settled.sum()<8 or t[-1]<29.9 or min(voltage[settled])<2.51 or max(voltage[settled])>4.19:
                    continue
                amps = float(np.median(current[settled]))
                if max(abs(current[settled]-amps)) > max(2., abs(amps)*.05):
                    continue
                v = np.interp(TIMES,t,voltage)
                training = temp==20 and cycle in (2,5,8) and line in (32,37)
                pulses.append({'temperature_c':temp,'soc':cycle/10,'line':line,
                    'current_a':amps,'c_rate':abs(amps)/78,'pre_voltage_v':float(voltage[0]),
                    'measured_temperature_c':float((x.T1C.iloc[0]+x.T2C.iloc[0])/2),
                    'time_s':TIMES.tolist(),'voltage_v':v.tolist(),
                    'delta_voltage_v':(v-voltage[0]).tolist(),
                    'split':'train' if training else 'heldout',
                    'source_file':path.name})
    return pulses, sources


def _scaled_function(original, input_name):
    scale = pybamm.InputParameter(input_name)
    def scaled(*args):
        return scale * original(*args)
    return scaled


class PulseModel:
    def __init__(self, parameters, soc, temperature_c):
        p = parameters.copy()
        for electrode in ('Negative','Positive'):
            key=f'{electrode} electrode exchange-current density [A.m-2]'
            p.update({key:_scaled_function(p[key],NAMES[0])})
            key=f'{electrode} particle diffusivity [m2.s-1]'
            value=p[key]
            if callable(value):
                p.update({key:_scaled_function(value,NAMES[2])})
            else:
                p.update({key:value*pybamm.InputParameter(NAMES[2])})
        key='Electrolyte conductivity [S.m-1]'
        p.update({key:_scaled_function(p[key],NAMES[1]),
                  'Contact resistance [Ohm]':pybamm.InputParameter(NAMES[3]),
                  'Initial temperature [K]':temperature_c+273.15,
                  'Ambient temperature [K]':temperature_c+273.15,
                  'Current function [A]':pybamm.InputParameter('pulse_current_a')})
        model=pybamm.lithium_ion.DFN(options={'thermal':'isothermal','contact resistance':'true'})
        pts={getattr(pybamm.standard_spatial_vars,k):v for k,v in
             {'x_n':12,'x_s':10,'x_p':12,'r_n':14,'r_p':14}.items()}
        self.sim=pybamm.Simulation(model,parameter_values=p,var_pts=pts,
                   solver=pybamm.IDAKLUSolver(rtol=1e-7,atol=1e-8))
        self.soc=soc
        self.ocv = self._ocv(parameters,soc)

    @staticmethod
    def _ocv(p,soc):
        x,y=pybamm.lithium_ion.get_initial_stoichiometries(soc,p)
        un=p['Negative electrode OCP [V]'](x)
        up=p['Positive electrode OCP [V]'](pybamm.Scalar(y)).evaluate()
        return float(np.asarray(up-un).item())

    def predict(self,coefs,current_a, sensitivities=False):
        inputs=dict(zip(NAMES,map(float,coefs)))
        inputs['pulse_current_a']=float(current_a)
        sol=self.sim.solve([0.,30.],t_interp=np.r_[0.,TIMES],inputs=inputs,initial_soc=self.soc,
                           calculate_sensitivities=list(NAMES) if sensitivities else False)
        if sol.t[-1] < TIMES[-1]-1e-7:
            raise ValueError('Pulse terminated before requested time')
        v=np.asarray(sol['Voltage [V]'](TIMES),dtype=float).reshape(-1)
        if not np.isfinite(v).all():
            raise ValueError('Non-finite DFN pulse voltage')
        if sensitivities:
            jac=np.column_stack([np.interp(TIMES,sol.t,np.asarray(sol['Voltage [V]'].sensitivities[name]).reshape(-1))
                                 for name in NAMES])
            return v,v-self.ocv,jac
        return v,v-self.ocv


def run_fit(legacy,out,temperatures=(0,20,40),max_nfev=60,fit_diffusivity=False):
    parameters,identity,manifest=build_e78_candidate(legacy)
    pulses,sources=pulse_data(legacy,temperatures)
    train=[p for p in pulses if p['split']=='train']
    if len(train)!=6:
        raise ValueError(f'Expected six independent train pulses, got {len(train)}')
    models={}
    def model_for(p):
        key=(p['soc'],p['temperature_c'])
        if key not in models:
            models[key]=PulseModel(parameters,*key)
        return models[key]
    failures=[]
    cache={}
    free=[0,1,2,3] if fit_diffusivity else [0,1,3]
    def coefficients(x):
        transformed=np.array([0.,0.,0.,0.])
        transformed[free]=x
        return np.r_[np.exp(transformed[:3]),transformed[3]*.001]
    def evaluate(logp):
        key=tuple(logp)
        if cache.get('key')==key:
            return cache['r'],cache['j']
        coefs=coefficients(logp)
        result=[];jacs=[]
        for pulse in train:
            try:
                v,dv,jac=model_for(pulse).predict(coefs,pulse['current_a'],sensitivities=True)
                result.extend((dv-np.array(pulse['delta_voltage_v']))*1000)
                jacs.append((jac*np.r_[coefs[:3],.001]*1000)[:,free])
            except (ValueError,pybamm.SolverError) as e:
                failures.append(str(e)[:160])
                return np.full(len(train)*len(TIMES),1e5),np.zeros((len(train)*len(TIMES),len(free)))
        cache.update(key=key,r=np.array(result),j=np.vstack(jacs))
        return cache['r'],cache['j']
    def residual(logp):
        return evaluate(logp)[0]
    def jacobian(logp):
        return evaluate(logp)[1]
    initial=np.array([0.,0.,0.,0.1])[free]
    lo=np.r_[np.log(LOWER[:3]),LOWER[3]/.001][free]
    hi=np.r_[np.log(UPPER[:3]),UPPER[3]/.001][free]
    baseline=residual(np.zeros(len(free)))
    start=time.monotonic()
    fit=least_squares(residual,initial,jac=jacobian,bounds=(lo,hi),max_nfev=max_nfev,
                      x_scale='jac',loss='soft_l1',f_scale=5.)
    coefs=coefficients(fit.x)
    fitted_train=residual(fit.x)
    singular=np.linalg.svd(fit.jac,compute_uv=False)
    records=[]
    for pulse in pulses:
        row={k:v for k,v in pulse.items() if k not in ('voltage_v','delta_voltage_v')}
        row['measured_voltage_v']=pulse['voltage_v']
        row['measured_delta_voltage_v']=pulse['delta_voltage_v']
        try:
            v,dv=model_for(pulse).predict(coefs,pulse['current_a'])
            before_v,before_dv=model_for(pulse).predict([1.,1.,1.,0.],pulse['current_a'])
            e=dv-np.array(pulse['delta_voltage_v'])
            absolute=v-np.array(pulse['voltage_v'])
            row.update(status='solved',predicted_voltage_v=v.tolist(),predicted_delta_voltage_v=dv.tolist(),
                baseline_delta_rmse_mv=float(np.sqrt(np.mean((before_dv-np.array(pulse['delta_voltage_v']))**2))*1000),
                delta_rmse_mv=float(np.sqrt(np.mean(e**2))*1000),delta_max_abs_mv=float(np.max(abs(e))*1000),
                absolute_rmse_mv=float(np.sqrt(np.mean(absolute**2))*1000),
                absolute_max_abs_mv=float(np.max(abs(absolute))*1000))
        except (ValueError,pybamm.SolverError) as e:
            row.update(status='failed',error=str(e))
        records.append(row)
    def summary(split,temp=None):
        rr=[r for r in records if r['split']==split and (temp is None or r['temperature_c']==temp)]
        good=[r for r in rr if r['status']=='solved']
        return {'pulses':len(rr),'solved':len(good),'failed':len(rr)-len(good),
            'median_delta_rmse_mv':float(np.median([r['delta_rmse_mv'] for r in good])) if good else None,
            'worst_delta_max_abs_mv':max((r['delta_max_abs_mv'] for r in good),default=None),
            'median_absolute_rmse_mv':float(np.median([r['absolute_rmse_mv'] for r in good])) if good else None,
            'median_baseline_delta_rmse_mv':float(np.median([r['baseline_delta_rmse_mv'] for r in good])) if good else None}
    report={'schema_version':1,'status':'limited_effective_pulse_fit_not_unique_E78_material_identification',
        'base_parameter_sha256':identity['parameter_sha256'],'sources':sources,
        'model':'PyBaMM DFN isothermal, no aging; contact resistance enabled',
        'split_definition':'Train ONLY 20C SOC20/50/80 +/-0.5C. All remaining pulses held out; no heldout residual affects optimization.',
        'initial_condition':'Each independent pulse begins uniform equilibrium at source nominal SOC. Measured pre-voltage only defines target delta, never shifts the predicted absolute curve.',
        'time_samples_s':TIMES.tolist(),'fitted_parameters':dict(zip(NAMES,map(float,coefs))),
        'free_parameters':[NAMES[k] for k in free],
        'fixed_parameters':{} if fit_diffusivity else {'solid_diffusivity_scale':1.0},
        'fixed_diffusivity_reason':None if fit_diffusivity else 'Thirty-second pulses do not justify a unique solid diffusion estimate. The exploratory four-variable fit reached its upper bound; retain and disclose the prior instead of interpreting that compensating value as a measured diffusion coefficient.',
        'bounds':dict(zip(NAMES,zip(LOWER.tolist(),UPPER.tolist()))),
        'optimizer':{'success':bool(fit.success),'message':fit.message,'nfev':int(fit.nfev),'cost':float(fit.cost),'runtime_s':time.monotonic()-start,
            'jacobian_method':'IDAKLU forward sensitivities with chain rule, not relative finite differences at zero log-scale',
            'baseline_train_rmse_mv':float(np.sqrt(np.mean(baseline**2))),
            'fitted_train_rmse_mv':float(np.sqrt(np.mean(fitted_train**2))),
            'jacobian_singular_values':singular.tolist(),
            'parameter_identifiability':'not established; common multipliers cannot assign electrode-specific causes',
            'solver_failures_during_optimization':len(failures)},
        'train':summary('train'),'heldout':summary('heldout'),
        'heldout_by_temperature':{str(t):summary('heldout',t) for t in temperatures},
        'records':records,
        'limitations':['Conditional fresh-cell pulse response only, not lifetime validation.',
            'Uniform equilibrium initial states omit incomplete prior pulse relaxation.',
            '20C full-cell OCV and transferred constitutive temperature laws remain priors.',
            'No validation against independent whole drive trajectories or simultaneous thermal predictions.',
            'File/test numbers are not independently verified physical specimen IDs; this split does not establish generalization to a new battery.',
            'A fit is not an automatically accepted deployment. Review all heldout failures/errors before adoption.']}
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf8')
    print(json.dumps({k:report[k] for k in ('status','fitted_parameters','optimizer','train','heldout','heldout_by_temperature')},indent=2),flush=True)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--legacy-root',type=Path,default=ROOT.parent/'ev_battery_simulator')
    p.add_argument('--output',type=Path,default=ROOT/'calibration/e78_dynamic_fit.json')
    p.add_argument('--temperatures',type=int,nargs='+',default=[0,20,40])
    p.add_argument('--max-nfev',type=int,default=60)
    p.add_argument('--fit-diffusivity',action='store_true',help='Exploratory only: include common solid D scale; not used in the bounded deployment profile')
    args=p.parse_args()
    out=args.output.resolve()
    if out.parent!=(ROOT/'calibration').resolve() or not out.name.startswith('e78_dynamic_fit'):
        raise ValueError('Write only calibration/e78_dynamic_fit*.json in new project')
    run_fit(args.legacy_root.resolve(),out,args.temperatures,args.max_nfev,args.fit_diffusivity)


if __name__=='__main__':
    main()
