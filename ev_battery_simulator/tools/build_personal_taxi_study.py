"""Prepare a daily personal-taxi study protocol without running a battery.

Incheon TIMS vehicle-day statistics anchor the rounded experimental workload.
The existing ID.3/E78 physics, calibration and generic study runner are retained.
Execution remains deferred until the downstream preprocessor contract is known.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.build_taxi_study import build_protocol as build_base_protocol
from tools.run_dfn_study import digest, validate_protocol


REPORT_URL = (
    'https://www.ii.re.kr/base/linked/report/preview?atchSeq=1&boardNo=18140'
    '&div=A1&projcd=1024GH0079&seq=2'
)
REPORT_PAGE_URL = (
    'https://www.ii.re.kr/base/board/read?boardManagementNo=14&boardNo=18140'
    '&menuLevel=2&menuNo=76'
)


def build_protocol(*, target_cycles=100, workers=4,
                   battery_id='taxi_personal_20261105', seed=42, blocks=4,
                   preview_demand=True):
    """Return the validated preparation protocol; never execute a DFN cycle."""
    payload = build_base_protocol(
        target_cycles=target_cycles, distance_km=160.0, max_speed_kph=50.0,
        operating_duration_s=8 * 3600, cycle_duration_s=24 * 3600,
        temperature_c=20.0, powered_wait_w=400.0, workers=workers,
        battery_id=battery_id, seed=seed, blocks=blocks,
        preview_demand=preview_demand,
    )
    config, study = payload['config'], payload['study']
    config['scenario_id'] = 'personal_taxi_daily_synthetic_v1'
    for phase in config['phases']:
        phase['name'] = 'personal_' + phase['name']
        if phase['mode'] == 'charge':
            phase['duration_s'] = 2 * 3600

    study.pop('protocol_sha256')
    study.update(
        study_id=f'personal_taxi_daily_{target_cycles}_v1',
        execution_state='awaiting_preprocessor_contract',
        execution_policy=(
            'Preparation only. Do not launch until Hyeon preprocessor code and '
            'all downstream model feature requirements have been checked.'
        ),
        physical_cycle_data_state='deferred_not_generated',
        calendar_cycles_per_operating_day=1,
        interpretation=(
            'One 24-hour experimental day is one operational cycle, not one EFC. '
            f'{target_cycles} completed cycles represent {target_cycles} '
            'uninterrupted experimental operating days only if every daily '
            'envelope finishes.'
        ),
        distance_policy=(
            '160 km is a strict per-cycle experimental target. If SOC 20% or '
            'physical limits are reached first, stop and report the incomplete '
            'day; never invent the remaining distance.'
        ),
        charge_budget_s_meaning=(
            'Runner-compatible legacy field: the full 16-hour charge plus '
            'off-park envelope, not permitted active charging duration.'
        ),
        charge_duration_cap_s=2 * 3600,
        off_park_policy=(
            'The charge phase has a 2-hour maximum and stops on reaching 80% '
            'SOC. The existing runner then appends only the actual remaining '
            'off-park time to reach the 24-hour cycle. A cycle cannot complete '
            'without the charge target and prescribed drive distance.'
        ),
        empirical_reference=dict(
            title='제5차 인천광역시 택시총량제 산정용역',
            publisher='인천연구원', publication_year=2025,
            publication_month='2025-03', observation_year=2024,
            observation_period='2024-06 through 2024-11',
            geography='Incheon taxi business area excluding Ganghwa and Ongjin',
            taxi_type='personal taxi', source_system='TIMS',
            source_url=REPORT_URL, report_page_url=REPORT_PAGE_URL,
            report_printed_page=72, pdf_page_number=82,
            distance_table='5-5', time_table='5-6',
            measured_vehicle_day_total_distance_km=161.5,
            measured_vehicle_day_total_time_h=7.76,
            distance_includes='Passenger-occupied plus empty vehicle distance',
            time_includes=(
                'Passenger-occupied plus empty vehicle time; report defines '
                'the boundary as departure/operation start to return/operation end'
            ),
            limitation=(
                'Administrative vehicle-day values include missing records '
                'under the taxi-supply calculation guideline. They are not '
                'cleaned active-shift means, current Seoul means, electric-taxi '
                'telemetry, or a measured speed trace.'
            ),
        ),
        assumptions=[
            '160 km and 8 hours are rounded experimental workload choices anchored to Incheon personal-taxi TIMS values of 161.5 km/vehicle/day and 7.76 h/vehicle/day for June-November 2024; not measured current Seoul means.',
            'One 24-hour experiment envelope comprises 8 hours of prescribed driving plus powered waiting and 16 hours available for charging plus off-park rest. This does not assert an uninterrupted measured 8-hour driver shift.',
            '50 km/h is the synthetic urban trace cap, not the average speed or a universal taxi/legal limit. No 80 km/h fast-road segment is added.',
            '20 C constant ambient, 400 W powered waiting, DC 50 kW charging, a 2-hour active charge cap and an 80% target are experiment choices, not fleet survey averages.',
            'The existing ID.3/E78 vehicle and battery are used under a personal-taxi workload; this does not identify a commercial Korean taxi battery.',
            f'Sensor noise is OFF and identical driving is repeated. {target_cycles} cycles do not create measured RUL labels or independent train/test samples.',
            'Off-park power retains the prior user-selected Tesla owner-guidance transfer; it is not measured ID.3 or personal-taxi sleep power.',
            'Ageing retains the existing measured E78 commuter projection. That source used 72-80% SOC and 11 kW AC vehicle-equivalent charging; this personal-taxi workload is not a matched ageing experiment.',
            'Powered waiting uses 400 W electrical demand with the existing rest-mode passive thermal boundary. Cabin HVAC and powered-wait battery cooling are not separately identified.',
            'Physical cycle data and compatibility with every downstream model remain unverified until Hyeon preprocessor code and its feature contract are available. No DFN cycle is launched by this builder.',
        ],
        feature_compatibility=dict(
            status='awaiting_preprocessor_contract',
            scope='All downstream models and every target cycle',
            target_cycles=target_cycles,
            preprocessor_code_received=False,
            validated_models=[],
            compatible_model_count=None,
            feature_contract=None,
            physical_cycle_data_available=False,
        ),
    )
    route = study['route_generation']
    route.pop('route_is_seoul_measured')
    route.update(
        route_is_measured=False,
        workload_reference_geography='Incheon, excluding Ganghwa and Ongjin',
        repeated_seed_policy=(
            f'All blocks and all {target_cycles} cycles use the same '
            'deterministic source-pattern composition. Do not split them '
            'randomly into independent train/test sets.'
        ),
    )
    timetable = study['timetable']
    for phase in timetable['phases']:
        phase['name'] = 'personal_' + phase['name']
    timetable.update(
        daily_distance_km=160.0,
        charge_duration_cap_s=2 * 3600,
        minimum_offpark_after_max_charge_s=14 * 3600,
        remaining_offpark_calculation='86400 s minus actual operation-and-charge elapsed time',
    )
    preview = study['dry_workload_preview']
    preview['cycle_net_requested_drive_kwh'] = preview.pop('shift_net_requested_drive_kwh')
    study['output_contract']['downstream_feature_compatibility'] = 'awaiting_preprocessor_contract'
    payload = validate_protocol(payload)
    payload['study']['protocol_sha256'] = digest(payload)
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--cycles', type=int, default=100)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--battery-id', default='taxi_personal_20261105')
    args = parser.parse_args()
    value = build_protocol(target_cycles=args.cycles, workers=args.workers,
                           battery_id=args.battery_id)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write('\n')
    print(json.dumps(dict(
        path=str(args.output.resolve()), sha256=value['study']['protocol_sha256'],
        execution_state=value['study']['execution_state'],
        timetable=value['study']['timetable'],
        dry_workload_preview=value['study']['dry_workload_preview'],
    ), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
