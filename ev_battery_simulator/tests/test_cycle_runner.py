"""Cycle orchestration tests independent of the expensive 216-cell plant."""
from copy import deepcopy
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import run_cycles


def config(initial_soc=80, count=2):
    return dict(lifetime=dict(enabled=True,battery_id="test_cycles",repeat_days=1),
        cycling=dict(cycle_count=count,discharge_stop_mode="soc",upper_soc_pct=80,
            lower_soc_pct=20,post_charge_rest_s=0,max_stage_duration_s=100),
        battery=dict(model="Thevenin",initial_soc_pct=initial_soc,charge_target_soc_pct=80),
        bms=dict(soc_initial_bias_pct=0),
        phases=[dict(name="discharge",mode="drive",duration_s=100,
                     cycle_stage="discharge",stop_soc_pct=20,stop_when="below",repeat_profile=True),
                dict(name="charge",mode="charge",duration_s=100,
                     cycle_stage="charge",stop_soc_pct=80,stop_when="above",
                     charger_power_kw=7,charger_type="AC",charger_efficiency=.93)])


class FakeStore:
    def __init__(self, snapshot=None):
        self.snapshot=deepcopy(snapshot)
    def list_batteries(self):
        return [{"battery_id":"test_cycles"}] if self.snapshot else []
    def get_battery(self, battery_id):
        return {"battery_id":battery_id,"snapshot":deepcopy(self.snapshot)}


class FakePlant:
    def __init__(self, store, incomplete_cycle=None, interrupted_cycle=None,
                 failed_preparation=False):
        self.store=store;self.calls=[]
        self.incomplete_cycle=incomplete_cycle
        self.interrupted_cycle=interrupted_cycle
        self.failed_preparation=failed_preparation

    def __call__(self, c, progress, history_db=None):
        self.calls.append(deepcopy(c))
        context=c["cycle_context"];cycle_id=context["cycle_id"]
        saved=self.store.snapshot or {}
        start=float(saved.get("elapsed_s",0))
        initial=float((saved.get("observer") or {}).get("soc_bms",
                      c["battery"]["initial_soc_pct"]))
        preparation=cycle_id==0
        failed=((preparation and self.failed_preparation) or cycle_id==self.incomplete_cycle)
        interrupted=cycle_id==self.interrupted_cycle
        status="interrupted" if interrupted else "completed"
        end_soc=(initial+80)/2 if failed or interrupted else 80.
        mid_soc=(initial+end_soc)/2 if preparation else 20.
        prior_discharge=saved.get("discharge_ah",0.)
        prior_charge=saved.get("charge_ah",0.)
        prior_distance=saved.get("odometer_km",0.)
        rows=[]
        for index,(dt,soc) in enumerate(((0.,initial),(5.,mid_soc),(10.,end_soc))):
            discharge=prior_discharge+(0. if preparation else 93.6 if index else 0.)
            charge=prior_charge+(31.2 if preparation and index==2 else 93.6 if index==2 else 0.)
            rows.append(dict(timestamp_s=start+dt,interval_s=0. if index==0 else 5.,
                pack_current_a=0. if index==0 else 1.,pack_voltage_v=400.-index,
                module_01_temperature_c=25.+index,cycle_id=cycle_id,
                cycle_stage="conditioning" if preparation else "discharge" if index<2 else "charge",
                mode=c["phases"][0]["mode"] if preparation else "drive" if index<2 else "charge",
                soc_bms_pct=soc,soh_bms_pct=100.,odometer_km=prior_distance+(0. if preparation else index/2),
                cumulative_discharge_ah=discharge,cumulative_charge_ah=charge,
                cumulative_discharge_kwh=discharge*.4,cumulative_charge_kwh=charge*.4))
        previous_completed=saved.get("completed_cycles",0)
        completed=previous_completed+(1 if cycle_id>0 and not failed and not interrupted else 0)
        snapshot=dict(elapsed_s=start+10,observer={"soc_bms":end_soc},
            last_cycle_id=max(cycle_id,saved.get("last_cycle_id",0)),
            completed_cycles=completed,discharge_ah=rows[-1]["cumulative_discharge_ah"],
            charge_ah=rows[-1]["cumulative_charge_ah"],odometer_km=rows[-1]["odometer_km"])
        self.store.snapshot=deepcopy(snapshot)
        progress("PROGRESS 80% | work | SOC=80.000000%")
        return dict(config=c,observations=rows,duration_s=10.,requested_duration_s=200,
            status=status,stop_reason="user interruption" if interrupted else "",
            final_checkpoint=snapshot,phase_terminations=[
                dict(phase=p["name"],target_reached=not failed and not interrupted,
                     reason="time_limit" if failed else "soc_target")
                for p in c["phases"]],
            lifetime=dict(battery_id="test_cycles",total_efc=rows[-1]["cumulative_discharge_ah"]/156,
                total_age_days=(start+10)/86400,start_timestamp_s=start,end_timestamp_s=start+10),
            soh_estimation={"soh_estimation_status":"waiting_for_soc_span"})


def fake_export(result, output):
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    team=output/"team_data";team.mkdir()
    rows=result["observations"]
    def write(name, values):
        with (team/name).open("w",encoding="utf-8-sig",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(values[0]));w.writeheader();w.writerows(values)
    write("obd_timeseries.csv",rows)
    write("cell_vit.csv",[dict(timestamp_s=r["timestamp_s"],cycle_id=r["cycle_id"],
        cycle_stage=r["cycle_stage"],interval_s=r["interval_s"],
        current_a=r["pack_current_a"],cell_id=cell,voltage_v=3.7)
        for r in rows for cell in (1,2)])
    write("drive_events.csv",[dict(timestamp_s=r["timestamp_s"],
        cycle_id=r["cycle_id"],pack_current_a=1.) for r in rows[1:]])
    manifest=dict(lifetime=result["lifetime"],battery_soc=dict(initial_bms_pct=rows[0]["soc_bms_pct"],
        final_bms_pct=rows[-1]["soc_bms_pct"]),status=result["status"],
        stop_reason=result["stop_reason"],duration_s=10.,requested_duration_s=200.,
        observation_rows=len(rows),columns=len(rows[0]))
    (output/"manifest.json").write_text(json.dumps(manifest),encoding="utf-8")
    (team/"metadata.json").write_text(json.dumps(manifest),encoding="utf-8")
    (output/"report.html").write_text("<html><body>latest segment</body></html>",encoding="utf-8")


class CycleRunnerTests(unittest.TestCase):
    def setUp(self):
        self.temp=TemporaryDirectory(dir=Path(__file__).resolve().parent,prefix=".cycle_runner_")
        self.base=Path(self.temp.name)
        self.logs=[]
    def tearDown(self):
        assert self.base.resolve().is_relative_to(Path(__file__).resolve().parent)
        self.temp.cleanup()

    def execute(self,c=None,saved=None,**behavior):
        store=FakeStore(saved)
        plant=FakePlant(store,**behavior)
        with patch("run_cycles.validate_config",side_effect=deepcopy), \
             patch("run_cycles.HistoryStore",return_value=store), \
             patch("evsim.simulator.run_simulation",side_effect=plant), \
             patch("evsim.export.export_run",side_effect=fake_export):
            result=run_cycles.run_cycles(c or config(),self.base/"result",self.logs.append)
        return result,plant,store

    def test_two_cycles_are_counted_separately_from_efc(self):
        m,p,_=self.execute()
        protocol=m["cycle_protocol"]
        self.assertEqual(protocol["completed_cycles"],2)
        self.assertEqual(protocol["total_completed_cycles"],2)
        self.assertAlmostEqual(protocol["total_efc"],1.2)
        self.assertEqual([c["cycle_context"]["cycle_id"] for c in p.calls],[1,2])
        self.assertEqual(m["observation_rows"],6)
        self.assertEqual(m["cell_vit_rows"],12)
        with (self.base/"result/private/diagnostics/cell_vit.csv").open(encoding="utf-8-sig") as f:
            rows=list(csv.DictReader(f))
        self.assertEqual([float(row["timestamp_s"]) for row in rows],
                         [0,0,5,5,10,10,10,10,15,15,20,20])
        for identity in {(r["cycle_id"],r["timestamp_s"]) for r in rows}:
            group=[r for r in rows if (r["cycle_id"],r["timestamp_s"])==identity]
            self.assertEqual({r["cell_id"] for r in group},{"1","2"})
            self.assertEqual(len(group),2)
        self.assertTrue((self.base/"result/private/sessions/cycle_000002/manifest.json").is_file())

    def test_low_soc_preparation_is_zero_and_excluded_from_completed_count(self):
        m,p,_=self.execute(config(initial_soc=60))
        self.assertEqual([c["cycle_context"]["cycle_id"] for c in p.calls],[0,1,2])
        self.assertEqual(p.calls[0]["phases"][0]["mode"],"charge")
        self.assertEqual(m["cycle_protocol"]["completed_cycles"],2)
        self.assertFalse(m["cycle_protocol"]["preparation_counted_as_cycle"])
        self.assertEqual(m["observation_rows"],9)
        self.assertEqual(m["duration_s"],30)
        self.assertTrue((self.base/"result/private/sessions/conditioning/manifest.json").is_file())

    def test_high_soc_preparation_uses_repeated_drive_to_upper(self):
        _,p,_=self.execute(config(initial_soc=90,count=1))
        phase=p.calls[0]["phases"][0]
        self.assertEqual(phase["mode"],"drive")
        self.assertEqual(phase["stop_when"],"below")
        self.assertEqual(phase["stop_soc_pct"],80)
        self.assertTrue(phase["repeat_profile"])

    def test_unreached_target_is_incomplete_even_if_solver_finished(self):
        m,p,_=self.execute(config(count=3),incomplete_cycle=2)
        self.assertEqual(len(p.calls),2)
        self.assertEqual(m["status"],"stopped_at_limit")
        self.assertEqual(m["cycle_protocol"]["completed_cycles"],1)
        self.assertEqual(m["cycle_protocol"]["total_completed_cycles"],1)
        self.assertFalse(m["cycle_protocol"]["current_request_completed"])
        with (self.base/"result/private/diagnostics/cycle_summary.csv").open(encoding="utf-8-sig") as f:
            rows=list(csv.DictReader(f))
        self.assertEqual([row["status"] for row in rows],["completed","incomplete"])
        self.assertIn("SOC target",rows[-1]["stop_reason"])

    def test_interruption_keeps_partial_observations_and_stops_repetition(self):
        m,p,_=self.execute(config(count=3),interrupted_cycle=2)
        self.assertEqual(m["status"],"interrupted")
        self.assertEqual(m["cycle_protocol"]["completed_cycles"],1)
        self.assertEqual(m["observation_rows"],6)
        self.assertEqual(len(p.calls),2)

    def test_preparation_failure_does_not_start_or_count_cycles(self):
        m,p,_=self.execute(config(initial_soc=60,count=2),failed_preparation=True)
        self.assertEqual(len(p.calls),1)
        self.assertEqual(m["cycle_protocol"]["completed_cycles"],0)
        self.assertEqual(m["cycle_protocol"]["preparation"]["cycle_id"],0)
        self.assertEqual(m["status"],"stopped_at_limit")

    def test_resume_uses_new_attempt_ids_and_preserves_completed_count(self):
        saved=dict(completed_cycles=5,last_cycle_id=7,elapsed_s=700,
            observer={"soc_bms":80},discharge_ah=500,charge_ah=510,odometer_km=100)
        m,p,store=self.execute(saved=saved)
        self.assertEqual([c["cycle_context"]["cycle_id"] for c in p.calls],[8,9])
        self.assertEqual(m["cycle_protocol"]["completed_cycles"],2)
        self.assertEqual(m["cycle_protocol"]["total_completed_cycles"],7)
        self.assertEqual(m["cycle_protocol"]["last_attempted_cycle_id"],9)
        self.assertAlmostEqual(m["battery_soc"]["initial_bms_pct"],80)
        self.assertEqual(store.snapshot["elapsed_s"],720)

    def test_existing_output_is_not_replaced(self):
        target=self.base/"result";target.mkdir();(target/"keep.txt").write_text("keep")
        with patch("run_cycles.validate_config",side_effect=deepcopy):
            with self.assertRaisesRegex(Exception,"already exists"):
                run_cycles.run_cycles(config(),target,self.logs.append)
        self.assertEqual((target/"keep.txt").read_text(),"keep")

    def test_missing_cycling_is_rejected(self):
        c=config();c.pop("cycling")
        with patch("run_cycles.validate_config",side_effect=deepcopy):
            with self.assertRaisesRegex(Exception,"cycling"):
                run_cycles.run_cycles(c,self.base/"result",self.logs.append)

    def test_report_and_metadata_explain_preparation_and_latest_segment(self):
        m,_,_=self.execute(config(initial_soc=60,count=1))
        page=(self.base/"result/report.html").read_text(encoding="utf-8")
        self.assertIn("cycle_id=0",page)
        self.assertIn("마지막 구간",page)
        self.assertEqual(m["event_timestamp_origin"],"saved_battery_start")
        self.assertEqual(m["cycle_protocol"]["execution_method"],
                         "each_cycle_fully_computed_2RC_no_extrapolation")

    def test_each_cycle_keeps_initial_sample_for_first_interval_integration(self):
        self.execute()
        team=self.base/"result/private/diagnostics"
        with (team/"cycle_summary.csv").open(encoding="utf-8-sig") as f:
            summaries=list(csv.DictReader(f))
        with (team/"obd_timeseries.csv").open(encoding="utf-8-sig") as f:
            observations=list(csv.DictReader(f))
        with (team/"cell_vit.csv").open(encoding="utf-8-sig") as f:
            cells=list(csv.DictReader(f))
        for summary in summaries:
            group=[row for row in observations if row["cycle_id"]==summary["cycle_id"]]
            self.assertEqual(float(group[0]["timestamp_s"]),float(summary["start_timestamp_s"]))
            self.assertEqual(float(group[0]["interval_s"]),0.)
            by_intervals=sum(float(r["pack_current_a"])*float(r["interval_s"]) for r in group)
            by_timestamps=sum(float(row["pack_current_a"])*(
                float(row["timestamp_s"])-float(previous["timestamp_s"]))
                for previous,row in zip(group,group[1:]))
            self.assertEqual(by_intervals,10.)
            self.assertEqual(by_timestamps,by_intervals)
            for cell in ("1","2"):
                cell_group=[row for row in cells if row["cycle_id"]==summary["cycle_id"]
                            and row["cell_id"]==cell]
                self.assertEqual(float(cell_group[0]["timestamp_s"]),
                                 float(summary["start_timestamp_s"]))
                self.assertEqual(float(cell_group[0]["interval_s"]),0.)

    def test_conditioning_boundary_keeps_new_cycle_initial_sample(self):
        self.execute(config(initial_soc=60,count=1))
        with (self.base/"result/private/diagnostics/obd_timeseries.csv").open(encoding="utf-8-sig") as f:
            rows=list(csv.DictReader(f))
        boundary=[row for row in rows if float(row["timestamp_s"])==10]
        self.assertEqual([row["cycle_id"] for row in boundary],["0","1"])
        self.assertEqual(float(boundary[-1]["interval_s"]),0.)

    def test_default_public_csv_is_exact_pack_raw_six_with_preparation_and_partial_attempt(self):
        manifest,plant,_=self.execute(config(initial_soc=60,count=3),incomplete_cycle=2)
        output=self.base/"result"
        team=output/"team_data"
        self.assertEqual(sorted(path.name for path in team.glob("*.csv")),["raw_input.csv"])
        with (team/"raw_input.csv").open(encoding="utf-8-sig",newline="") as handle:
            reader=csv.DictReader(handle)
            self.assertEqual(reader.fieldnames,["vehicle_id","cycle_id","timestamp_s",
                                               "voltage_v","current_a","temperature_c"])
            rows=list(reader)
        with (output/"private/diagnostics/obd_timeseries.csv").open(
                encoding="utf-8-sig",newline="") as handle:
            original=list(csv.DictReader(handle))
        self.assertEqual(len(rows),len(original))
        self.assertEqual(len(rows),manifest["observation_rows"])
        self.assertEqual([call["cycle_context"]["cycle_id"] for call in plant.calls],[0,1,2])
        self.assertEqual([row["cycle_id"] for row in rows],["0"]*3+["1"]*3+["2"]*3)
        self.assertEqual({row["vehicle_id"] for row in rows},{"test_cycles"})
        self.assertEqual(manifest["cycle_protocol"]["completed_cycles"],1)
        self.assertEqual(manifest["status"],"stopped_at_limit")
        self.assertEqual(manifest["columns"],6)
        self.assertEqual(manifest["public_export"]["basis"],"whole_pack")
        for raw,source in zip(rows,original):
            self.assertEqual(raw["timestamp_s"],source["timestamp_s"])
            self.assertEqual(raw["voltage_v"],source["pack_voltage_v"])
            self.assertEqual(raw["current_a"],source["pack_current_a"])
            self.assertEqual(float(raw["temperature_c"]),float(source["module_01_temperature_c"]))
        boundary=[row for row in rows if float(row["timestamp_s"])==10]
        self.assertEqual([row["cycle_id"] for row in boundary],["0","1"])
        self.assertTrue((output/"private/sessions/conditioning/manifest.json").is_file())
        self.assertTrue((output/"private/sessions/cycle_000002/manifest.json").is_file())

    def test_resumed_raw_output_keeps_original_positive_cycle_ids_and_absolute_seconds(self):
        saved=dict(completed_cycles=5,last_cycle_id=7,elapsed_s=700,
            observer={"soc_bms":80},discharge_ah=500,charge_ah=510,odometer_km=100)
        self.execute(saved=saved)
        with (self.base/"result/team_data/raw_input.csv").open(encoding="utf-8-sig") as handle:
            rows=list(csv.DictReader(handle))
        self.assertEqual([row["cycle_id"] for row in rows],["8"]*3+["9"]*3)
        self.assertEqual([float(row["timestamp_s"]) for row in rows],[700,705,710,710,715,720])

    def test_same_cycle_duplicate_boundary_is_removed_without_dropping_cells(self):
        def source(name,times):
            path=self.base/name
            with path.open("w",encoding="utf-8-sig",newline="") as f:
                writer=csv.DictWriter(f,fieldnames=["timestamp_s","cycle_id","cell_id"])
                writer.writeheader()
                writer.writerows(dict(timestamp_s=t,cycle_id=1,cell_id=cell)
                                 for t in times for cell in (1,2))
            return path
        target=self.base/"merged.csv";record={}
        run_cycles._merge_cycle_csv(source("first.csv",[0,5,10]),target,record)
        run_cycles._merge_cycle_csv(source("second.csv",[10,15,20]),target,record)
        with target.open(encoding="utf-8-sig") as f:
            rows=list(csv.DictReader(f))
        self.assertEqual(len(rows),10)
        self.assertEqual([float(row["timestamp_s"]) for row in rows],[0,0,5,5,10,10,15,15,20,20])


if __name__=="__main__":
    unittest.main()

