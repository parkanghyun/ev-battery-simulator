"""Build an auditable synthetic Seoul two-shift taxi study; never step a battery.

The historical labour survey is a workload reference, not an EV telemetry dataset.
All physical battery and calibrated vehicle parameters come from id3_dfn.json.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evsim.config import ConfigError, read_config, validate_config
from evsim.data_drive import DataDriveProfile
from evsim.operating import parking_power_w, parking_reference
from evsim.vehicle import drive_demand

REPORT_URL = ('https://file.ltoss.co.kr/updata/newout/upload/185/170802131303000001989/'
              '%EC%84%9C%EC%9A%B8%EB%85%B8%EB%8F%99%EA%B6%8C%EC%9D%B5%EC%84%BC%ED%84%B0%EC%97%B0%EA%B5%AC%EB%B3%B4%EA%B3%A0%EC%84%9C-'
              '%EC%84%9C%EC%9A%B8%ED%83%9D%EC%8B%9C%EA%B8%B0%EC%82%AC%EB%85%B8%EB%8F%99%EC%8B%A4%ED%83%9C%EC%99%80%EC%A7%80%EC%9B%90%EB%B0%A9%EC%95%88161231.pdf#page=59')


def route_demand(route, vehicle):
    """Integrate prescribed demand only, using the simulator's one-second grid.

    This ignores SOC/temperature-dependent regenerative clipping and battery
    losses. It is a workload preview, never battery energy/SOC validation.
    """
    elapsed = distance = discharge = regeneration = stopped = 0.0
    intervals = 0
    while elapsed < route.duration_s - 1e-9:
        dt = min(1.0, route.duration_s - elapsed)
        dt = min(dt, route.next_event_after(elapsed) - elapsed)
        v0, grade = route.at(elapsed)
        v1, _ = route.at(elapsed + dt)
        values = drive_demand(vehicle, v0, v1, grade, dt)
        power = values['requested_battery_power_w']
        distance += values['distance_km']
        discharge += max(power, 0.0) * dt / 3_600_000
        regeneration += max(-power, 0.0) * dt / 3_600_000
        stopped += dt if max(abs(v0), abs(v1)) < 1e-9 else 0.0
        elapsed += dt
        intervals += 1
    return dict(duration_s=elapsed, distance_km=distance,
        positive_requested_kwh=discharge, negative_requested_regen_kwh=regeneration,
        net_requested_kwh=discharge-regeneration, stationary_trace_s=stopped,
        native_intervals=intervals)


def build_protocol(*, target_cycles=100, distance_km=220.0, max_speed_kph=50.0,
                   operating_duration_s=36000.0, cycle_duration_s=43200.0,
                   temperature_c=20.0, powered_wait_w=400.0, workers=4,
                   battery_id='taxi_seoul_2shift_20261104', seed=42, blocks=4,
                   preview_demand=True):
    """Return immutable-study wrapper; runner adds remaining off-park each cycle."""
    if type(target_cycles) is not int or not 1 <= target_cycles <= 10000:
        raise ConfigError('target_cycles must be an integer in1..10000')
    if type(blocks) is not int or not 1 <= blocks <= 8:
        raise ConfigError('blocks must be an integer in1..8')
    if not (0 < operating_duration_s < cycle_duration_s <= 86400):
        raise ConfigError('Require0 < operating duration < cycle duration <=86400s')
    if not (math.isfinite(powered_wait_w) and 0 <= powered_wait_w <= 1000):
        raise ConfigError('Powered waiting must be explicit0..1000W')
    c = read_config(ROOT/'configs/id3_dfn.json')
    c['scenario_id'] = 'seoul_two_shift_taxi_synthetic_v1'
    c['seed'] = seed
    c['sample_period_s'] = 1
    c['battery'].update(initial_soc_pct=80, initial_temperature_c=temperature_c,
        charge_target_soc_pct=80, dfn_parallel_workers=workers)
    c['sensors']['enabled'] = False
    c['lifetime'] = dict(enabled=True, battery_id=battery_id, repeat_days=1)
    c['cycling'] = dict(cycle_count=target_cycles, discharge_stop_mode='distance',
        upper_soc_pct=80, lower_soc_pct=20, post_charge_rest_s=0,
        max_stage_duration_s=cycle_duration_s)
    spec = dict(mode='urban', distance_km=distance_km/blocks,
        max_speed_kph=max_speed_kph, hard_acceleration_count=0, hard_braking_count=0)
    route = DataDriveProfile(spec, c['vehicle'], seed)
    driving_s = route.duration_s*blocks
    waiting_s = operating_duration_s-driving_s
    if waiting_s < -1e-6:
        raise ConfigError(f'Drive trace needs {driving_s/3600:.3f}h, beyond the operating budget; do not compress it')
    if 0 < waiting_s/blocks < 1:
        raise ConfigError('Waiting block must be zero or at least one second')
    c['phases'] = []
    timeline = []
    time_s = 0.0
    for i in range(blocks):
        phase = dict(name=f'taxi_drive_{i+1:02d}', mode='drive', duration_s=route.duration_s,
            ambient_temperature_c=temperature_c, data_drive=deepcopy(spec),
            sample_period_s=1, cycle_stage='discharge')
        c['phases'].append(phase)
        timeline.append(dict(name=phase['name'], purpose='synthetic urban driving including signal stops',
            start_s=time_s, end_s=time_s+phase['duration_s'], distance_km=spec['distance_km']))
        time_s += phase['duration_s']
        if waiting_s > 1e-6:
            phase = dict(name=f'powered_passenger_wait_{i+1:02d}', mode='rest',
                duration_s=waiting_s/blocks, ambient_temperature_c=temperature_c,
                park_power_w=powered_wait_w, sample_period_s=30, cycle_stage='rest_after_discharge')
            c['phases'].append(phase)
            timeline.append(dict(name=phase['name'], purpose='powered passenger/meal waiting, explicit assumed load',
                start_s=time_s, end_s=time_s+phase['duration_s'], requested_power_w=powered_wait_w))
            time_s += phase['duration_s']
    charge_budget = cycle_duration_s-operating_duration_s
    c['phases'].append(dict(name='taxi_dc_charge', mode='charge', duration_s=charge_budget,
        ambient_temperature_c=temperature_c, charger_type='DC', charger_power_kw=50,
        charger_efficiency=.96, sample_period_s=30, stop_soc_pct=80, stop_when='above', cycle_stage='charge'))
    c = validate_config(c)
    preview = route_demand(route, c['vehicle']) if preview_demand else None
    off_power = parking_power_w(c)
    aging_artifact_path=ROOT.parent/'ev_battery_electrochemical/datasets/e78_aging_model.json'
    aging_artifact_bytes=aging_artifact_path.read_bytes()
    aging_profile=json.loads(aging_artifact_bytes)['profiles']['commuter']
    expected_drive_rows = blocks*((preview['native_intervals'] if preview else math.ceil(route.duration_s))+1)
    study = dict(protocol_version=1, study_id='seoul_two_shift_taxi_100_v1', target_cycles=target_cycles,
        cycle_duration_s=cycle_duration_s, operating_duration_s=operating_duration_s,
        charge_budget_s=charge_budget, expected_distance_km=distance_km,
        min_free_gib=4, min_driving_soc_pct=20, off_park_power_w=off_power,
        ambient_temperature_c=temperature_c, calendar_cycles_per_operating_day=2,
        interpretation='One12-hour shift envelope is one operational cycle; not oneEFC.100cycles represent50uninterrupted operating days only if all envelopes finish.',
        distance_policy='220km is a strict target. If SOC20%/physical limits are met first, stop and report the incomplete shift; never invent the remaining distance.',
        off_park_policy='After actual successful charging, append only the remaining off-park time to reach the12-hour envelope. Charging beyond its2-hour budget is a schedule-overrun failure.',
        initial_soc_pct=80, charging_target_soc_pct=80, charger_type='DC', charger_power_kw=50,
        route_generation=dict(mode='urban', max_speed_kph=max_speed_kph, blocks=blocks,
            distance_per_block_km=spec['distance_km'], seed=seed,
            added_hard_accelerations=0, added_hard_brakes=0,
            normal_acceleration_and_braking=True,
            route_is_seoul_measured=False,
            repeated_seed_policy='All blocks and all100cycles use the same deterministic source-pattern composition. Do not split them randomly into independent train/test sets.'),
        timetable=dict(driving_including_signal_stops_s=driving_s, additional_powered_waiting_s=waiting_s,
            powered_waiting_load_w=powered_wait_w, operating_total_s=operating_duration_s,
            charge_and_offpark_budget_s=charge_budget, daily_distance_km=distance_km*2,
            total_requested_distance_km=distance_km*target_cycles, phases=timeline),
        dry_workload_preview=dict(method='Longitudinal requested power only; no DFN solve, regenerative clipping or battery losses.',
            per_block=preview, shift_net_requested_drive_kwh=preview['net_requested_kwh']*blocks if preview else None,
            additional_wait_requested_kwh=waiting_s*powered_wait_w/3_600_000,
            moving_grid_rows_upper_estimate=expected_drive_rows,
            battery_or_soc_validation=False),
        empirical_reference=dict(year=2016, title='서울시 택시기사의 노동실태와 지원방안', source_url=REPORT_URL,
            report_printed_page=44, driver_per_shift_distance_km=232.2,
            garage_departure_to_return_h=10.3, operating_including_passenger_wait_h=9.5, meal_rest_h=.8,
            limitation='Historical labour survey, not current electric-taxi telemetry or a measured Seoul speed trace.'),
        assumptions=[
            '220km and10h operating are rounded engineering choices informed by the historical survey; not measured current means.',
            'Two identical12h shift envelopes yield24h; driver identities are not separate batteries.',
            '50km/h is this synthetic urban trace cap, not the average speed and not a claimed universal taxi/legal limit. No80km/h fast-road segment in this baseline.',
            '20C constant ambient,400W powered waiting,DC50kW charging and80% target are experiment choices, not fleet survey averages.',
            'The existing ID.3/E78 vehicle and battery are used under taxi workload; this does not identify a commercial Korean taxi battery.',
            'Sensor noiseOFF and repeated identical driving isolate synthetic ageing;100cycles do not create measured RUL labels.',
            'Off-park power retains the prior user-selected Tesla owner-guidance transfer; it is not measured ID.3 or taxi sleep power.',
            'Ageing retains the existing measured E78 commuter projection. That source used72-80%SOC and11kWAC vehicle-equivalent charging; this taxi workload is not a matched ageing experiment.',
            'Powered waiting uses400W electrical demand with the existing rest-mode passive thermal boundary. Cabin HVAC and powered-wait battery cooling are not separately identified.'
        ],
        aging_reference=dict(source_profile='commuter',artifact_sha256=hashlib.sha256(aging_artifact_bytes).hexdigest(),
            source_ambient_temperature_c=aging_profile['ambient_temperature_c'],
            source_conditions=aging_profile['conditions'],
            application_status='conditional_projection_to_user_defined_duty',operating_conditions_matched=False,
            in_domain_meaning='Existing numerical age/EFC/ambient screening only; not proof that SOC window, DC charge or taxi workload matches the source.',
            observed_efc_bounds=[0,aging_profile['curve']['discharge_efc'][-1]],
            observed_age_days_bounds=[0,aging_profile['curve']['age_days'][-1]],
            resistance_usable_as_cell_aging=aging_profile['resistance_usable_as_cell_aging']),
        off_park_reference=parking_reference(c),
        output_contract=dict(filename='raw_input.csv', columns=['vehicle_id','cycle_id','timestamp_s','voltage_v','current_a','temperature_c'],
            voltage_scope='pack', current_scope='pack', current_sign='discharge positive; charge/regeneration negative',
            temperature_sensor='module_01_temperature_c', time_unit='s',
            timestamps='absolute simulated seconds; native variable intervals retained; not uniformly1Hz'),
        completion_policy='A cycle completes only after all targeted drive distance, charge target and the remaining off-park envelope have finished. Preparations/partial work are never counted.')
    payload = dict(config=c, study=study)
    payload['study']['protocol_sha256'] = hashlib.sha256(json.dumps(payload,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()
    return payload


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--cycles',type=int,default=100)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--battery-id',default='taxi_seoul_2shift_20261104')
    parser.add_argument('--distance-km',type=float,default=220)
    args=parser.parse_args()
    value=build_protocol(target_cycles=args.cycles,workers=args.workers,battery_id=args.battery_id,distance_km=args.distance_km)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x',encoding='utf-8') as handle:
        json.dump(value,handle,indent=2,ensure_ascii=False,allow_nan=False)
        handle.write('\n')
    print(json.dumps(dict(path=str(args.output),sha256=value['study']['protocol_sha256'],timetable=value['study']['timetable'],
        dry_workload_preview=value['study']['dry_workload_preview']),ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
