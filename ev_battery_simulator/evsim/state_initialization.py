"""Causal DFN initialization from past current, not a future voltage target.

Reported BMS SOC can be recalibrated during a trip. It is an observer prior,
not permission to replace an already evolved electrochemical state.
"""
from copy import deepcopy
import hashlib
import json
import math
import numpy as np

from .config import ROOT, ConfigError, validate_config


def dfn_pack_from_current_history(config,history_rows,anchor_bms_soc_pct,*,warmup_s=180,
                                   source_id=None,source_sha256=None,progress=print):
    """Return an offline, nonpersistent pack with a past-input physical seed.

    Rows end at the observation cutoff, start at the initial SOC anchor, and
    contain timestamp_s, pack_current_a (mean over the preceding interval),
    battery_temperature_c and ambient_temperature_c. No voltage or future SOC
    is accepted. Only temperature at the warmup start initializes temperature;
    subsequent temperatures and reported endpoint SOC are never fed back.
    """
    c=validate_config(config)
    if c['battery']['parameter_set']=='M50T_COMPOSITE_DFN_RESEARCH':
        raise ConfigError('Past-current initialization currently uses the E78 78Ah and ID.3 BMS SOC map; it is not supported for M50T. Start a new M50T battery from its explicit initial SOC or resume its saved physical state')
    if c['battery']['model']!='DFN' or c.get('lifetime',{}).get('enabled',False):
        raise ConfigError('Past-current initialization requires a nonpersistent offline DFN replay; saved batteries already retain their state')
    required={'timestamp_s','pack_current_a','battery_temperature_c','ambient_temperature_c'}
    if not isinstance(history_rows,(list,tuple)) or len(history_rows)<2:
        raise ConfigError('Provide at least two past current boundaries')
    rows=[]
    for raw in history_rows:
        if not isinstance(raw,dict) or set(raw)!=required:
            raise ConfigError('History accepts only past time/current/temperature/ambient; no voltage or future SOC targets')
        if any(isinstance(raw[k],bool) or not isinstance(raw[k],(int,float,np.number)) or not math.isfinite(float(raw[k])) for k in required):
            raise ConfigError('Past current history must be finite numeric observations')
        rows.append({k:float(raw[k]) for k in sorted(required)})
    times=np.asarray([r['timestamp_s'] for r in rows]);dt=np.diff(times)
    if times[0]<0 or np.any(dt<=0):raise ConfigError('Past-current boundaries must be strictly increasing')
    if isinstance(anchor_bms_soc_pct,bool) or not math.isfinite(float(anchor_bms_soc_pct)) or not 0<=float(anchor_bms_soc_pct)<=100:
        raise ConfigError('Initial reported SOC anchor must be0..100 percent')
    if isinstance(warmup_s,bool) or not math.isfinite(float(warmup_s)) or not 0<float(warmup_s)<=1800:
        raise ConfigError('Past polarization window must be positive and at most1800s')
    mapping=json.loads((ROOT/'calibration/id3_bms.json').read_text(encoding='utf-8'))
    span,low=mapping['physical_soc_span'],mapping['physical_soc_low']
    parallel=c['battery']['parallel_cells'];physical_capacity=78.*parallel
    usable=physical_capacity*span
    currents=np.asarray([r['pack_current_a'] for r in rows])
    ah=np.r_[0.,np.cumsum(currents[1:]*dt/3600)]
    end=float(times[-1]);desired_start=max(times[0],end-float(warmup_s))
    first=max(0,int(np.searchsorted(times,desired_start,side='right'))-1)
    # The first interval can be shortened to the exact causal warmup boundary.
    start=max(desired_start,float(times[first]))
    consumed_before=float(ah[first])
    if first<len(rows)-1 and start>times[first]:
        consumed_before+=currents[first+1]*(start-times[first])/3600
    initial_bms_coordinate=float(anchor_bms_soc_pct)-100*consumed_before/usable
    target_bms_coordinate=float(anchor_bms_soc_pct)-100*float(ah[-1])/usable
    target_physical=low+span*target_bms_coordinate/100
    if not 0<=initial_bms_coordinate<=100 or not 0<=target_physical<=1:
        raise ConfigError('Recorded current history exceeds the supported SOC domain; no clipping or automatic reset is applied')
    seed=deepcopy(c)
    seed['battery']['initial_soc_pct']=initial_bms_coordinate
    seed['battery']['initial_temperature_c']=rows[first]['battery_temperature_c']
    from .battery import create_pack
    pack=create_pack(seed,progress=progress)
    pack.set_mode('drive')
    elapsed=0.
    for index in range(first+1,len(rows)):
        duration=times[index]-max(times[index-1],start)
        if duration<=0:continue
        pack.step(float(duration),rows[index]['pack_current_a'],rows[index-1]['ambient_temperature_c'],mode='drive')
        elapsed+=duration
    # Runtime operating limits and the reported BMS prior remain the requested
    # replay's. The electrochemical state and its original initialization stay
    # intact; no concentration or terminal-voltage reset occurs here.
    pack.full_config=deepcopy(c);pack.config=pack.full_config['battery']
    pack.initial_soc=np.array([cell['soc_pct']/100 for cell in pack.state['cells']])
    discrepancy=c['battery']['initial_soc_pct']-target_bms_coordinate
    flags=['reported_BMS_prior_is_not_physical_state_truth','initial_anchor_and_nominal_capacity_remain_uncertain']
    if abs(discrepancy)>2:flags.append('reported_SOC_disagrees_with_fixed_capacity_current_history')
    payload={'anchor_bms_soc_pct':float(anchor_bms_soc_pct),'rows':rows,'warmup_s':float(warmup_s)}
    pack.state_initialization_diagnostics={
        'method':'initial_reported_SOC_plus_all_past_signed_current_and_causal_polarization_seed',
        'history_first_timestamp_s':float(times[0]),'observation_cutoff_s':end,
        'warmup_start_s':float(start),'warmup_end_s':end,'warmup_simulated_s':float(elapsed),
        'physical_clock_offset_s':float(pack.state['time_s']),'public_window_clock_start_s':0.,
        'clock_contract':'solver_time = physical_clock_offset_s + public_window_elapsed_s; preserve DAE state without time rebasing',
        'counter_contract':'new public observation counters begin at the cutoff; warmup cell counters remain private and are not window consumption',
        'signed_history_ah':float(ah[-1]),'signed_polarization_window_ah':float(ah[-1]-consumed_before),
        'initial_reported_SOC_anchor_pct':float(anchor_bms_soc_pct),
        'latest_reported_BMS_prior_pct':c['battery']['initial_soc_pct'],
        'current_history_BMS_coordinate_reference_pct':target_bms_coordinate,
        'current_history_physical_reference_pct':100*target_physical,
        'reported_minus_history_reference_pp':discrepancy,'quality_flags':flags,
        'history_input_sha256':hashlib.sha256(json.dumps(payload,sort_keys=True,separators=(',',':')).encode()).hexdigest(),
        'source_id':source_id,'source_sha256':source_sha256,
        'voltage_targets_used':False,'future_observations_used':False,'nominal_cell_ah_changed':False,
        'scope':'causal state estimate from a supplied past record, not measured true SOC or a new SOH/RUL label'}
    return pack
