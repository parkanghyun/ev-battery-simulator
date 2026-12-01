"""Public observation integration, information boundaries and input screening."""
import csv
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from evsim.analysis import analyze_public_csv, write_observation_analysis


class ObservationAnalysisTests(unittest.TestCase):
    def setUp(self):
        self.temporary = TemporaryDirectory(dir=Path(__file__).resolve().parent,
                                           prefix=".analysis_")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.team = self.root/"team_data"
        self.team.mkdir()

    def csv(self, name, rows):
        with (self.team/name).open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader(); writer.writerows(rows)

    def pack(self, times=(0,10,20), currents=(0,36,-18), *, intervals=True,
             socs=(70,90,80), temperatures=(25,45,25)):
        result = []
        charge = discharge = 0.0
        for i,(time,current,soc,temperature) in enumerate(zip(times,currents,socs,temperatures)):
            dt = 0 if i == 0 else max(0,time-times[i-1])
            charge += max(-current,0)*dt/3600
            discharge += max(current,0)*dt/3600
            row = dict(timestamp_s=time, pack_voltage_v=400., pack_current_a=current,
                       soc_bms_pct=soc,battery_temp_min_c=temperature-1,
                       battery_temp_max_c=temperature,mode="drive",
                       odometer_km=100+i*.1,cumulative_charge_ah=charge,
                       cumulative_discharge_ah=discharge,
                       cumulative_charge_kwh=charge*.4,
                       cumulative_discharge_kwh=discharge*.4,
                       origin_pack_id="original")
            if intervals: row.update(interval_s=dt,cycle_id=1,cycle_stage="discharge")
            result.append(row)
        return result

    def cells(self, pack, *, volts=None, currents=None):
        result = []
        for index,row in enumerate(pack):
            for cell in (1,2):
                result.append(dict(timestamp_s=row["timestamp_s"],
                    **({key:row[key] for key in ("interval_s","cycle_id","cycle_stage")}
                       if "interval_s" in row else {}),
                    cell_id=cell,voltage_v=(volts[index] if volts else 3.9-.02*index),
                    current_a=(currents[index] if currents else row["pack_current_a"]*.3)
                              if cell == 1 else row["pack_current_a"]*.7,
                    temperature_c=25.,current_source="coupled_parallel_conductance_solution"))
        return result

    def install(self, pack=None, cells=None):
        pack = self.pack() if pack is None else pack
        self.csv("obd_timeseries.csv",pack)
        self.csv("cell_vit.csv",self.cells(pack) if cells is None else cells)
        return pack

    def soh(self, **changes):
        row=dict(timestamp_s=20,soh_bms_pct=100,soh_estimate_valid=False,
                 soh_last_update_s="",soh_capacity_updates=0,
                 soh_estimation_status="waiting_for_relaxation")
        row.update(changes)
        self.csv("soh_estimation.csv",[row])

    def test_held_current_integral_and_zero_interval_cycle_boundary_survive(self):
        pack=self.pack(times=(0,10,10,20),currents=(0,36,0,-18),
                       socs=(90,80,80,85),temperatures=(25,25,25,25))
        pack[2].update(cycle_id=2,cycle_stage="discharge")
        pack[3].update(cycle_id=2,cycle_stage="charge")
        self.install(pack)
        result=analyze_public_csv(self.team)
        self.assertAlmostEqual(result["summary"]["discharge_ah"],.1)
        self.assertAlmostEqual(result["summary"]["charge_ah"],.05)
        self.assertEqual(result["summary"]["duration_s"],20)
        self.assertEqual(result["quality"]["counters"]["rows"],4)
        self.assertEqual(result["quality"]["counters"]["equal_time_rows"],1)
        self.assertEqual(result["quality"]["status"],"ok")
        # Actual selected branch is .3 of pack in this fixture, not guessed Np=2.
        self.assertAlmostEqual(result["feature_readiness"]["discharge_screening"]["observed_discharge_ah"],.03)

    def test_ordinary_csv_uses_timestamp_differences_without_trapezoid_current(self):
        self.install(self.pack(intervals=False))
        result=analyze_public_csv(self.team)
        self.assertAlmostEqual(result["summary"]["discharge_ah"],.1)
        self.assertAlmostEqual(result["summary"]["charge_ah"],.05)
        self.assertEqual(result["summary"]["interval_basis"],"successive timestamp differences")

    def test_soc_temperature_exposure_uses_crossing_time_not_endpoint_count(self):
        self.install()
        summary=analyze_public_csv(self.team)["summary"]
        # SOC 70 -> 90 crosses 80 at 5s; 90 -> 80 stays at/above 80 for 10s.
        self.assertAlmostEqual(summary["high_soc_time_s"],15)
        self.assertAlmostEqual(summary["high_temperature_time_s"],10)
        self.assertAlmostEqual(summary["charge_kwh"],.02)
        self.assertAlmostEqual(summary["discharge_kwh"],.04)

    def test_nan_backwards_time_and_interval_mismatch_are_reported_not_hidden(self):
        pack=self.pack()
        pack[1]["pack_current_a"]=float("nan")
        pack[2]["timestamp_s"]=5
        self.install(pack)
        result=write_observation_analysis(self.team)
        self.assertEqual(result["quality"]["status"],"invalid")
        self.assertFalse(result["quality"]["usable_for_observation_summary"])
        self.assertEqual(result["quality"]["counters"]["backward_timestamps"],1)
        self.assertIn("non_finite_values",{item["code"] for item in result["quality"]["issues"]})
        json.dumps(result,allow_nan=False)
        pack=self.pack();pack[1]["interval_s"]=9
        self.install(pack)
        self.assertEqual(analyze_public_csv(self.team)["quality"]["counters"]["interval_time_mismatches"],1)

    def test_missing_columns_return_invalid_report_for_orchestration(self):
        self.csv("obd_timeseries.csv",[dict(timestamp_s=0,pack_current_a=1)])
        self.csv("cell_vit.csv",[dict(timestamp_s=0,current_a=.5)])
        result=write_observation_analysis(self.team)
        self.assertEqual(result["quality"]["status"],"invalid")
        self.assertFalse(result["feature_readiness"]["paper_ready"])
        self.assertEqual(result["feature_readiness"]["overall"],"blocked")
        self.assertIsNone(result["soh"]["value_pct"])

    def test_counter_disagreement_is_visible_and_does_not_rewrite_current(self):
        pack=self.install()
        pack[-1]["cumulative_discharge_ah"]=9
        self.csv("obd_timeseries.csv",pack)
        result=analyze_public_csv(self.team)
        self.assertIn("discharge_integral_counter_mismatch",
                      {item["code"] for item in result["quality"]["issues"]})
        self.assertAlmostEqual(result["summary"]["discharge_ah"],.1)

    def test_counter_reset_inside_trace_is_not_hidden_by_positive_endpoint_delta(self):
        pack=self.pack(times=(0,1,2,3),currents=(0,5,5,5),socs=(60,)*4,
                       temperatures=(25,)*4)
        for row,energy in zip(pack,(10,11,1,12)):
            row["cumulative_discharge_kwh"]=energy
        self.install(pack)
        result=analyze_public_csv(self.team)
        self.assertIsNone(result["summary"]["discharge_kwh"])
        self.assertGreater(result["quality"]["counters"]["counter_resets"],0)

    def test_long_gaps_are_screening_warnings(self):
        self.install(self.pack(times=(0,1,2,3,4,100,101),currents=(0,1,1,1,1,1,1),
                               socs=(60,)*7,temperatures=(25,)*7))
        result=analyze_public_csv(self.team)
        self.assertEqual(result["quality"]["counters"]["suspected_gap_intervals"],1)
        self.assertIn("suspected_collection_gaps",
                      {item["code"] for item in result["quality"]["issues"]})
        self.assertIn("screening",result["thresholds"]["classification"])

    def test_prior_100_is_waiting_and_never_presented_as_measured_health(self):
        self.install(); self.soh()
        result=analyze_public_csv(self.team)
        self.assertEqual(result["soh"]["status"],"waiting")
        self.assertIsNone(result["soh"]["value_pct"])
        self.assertFalse(result["soh"]["estimate_valid"])
        self.assertTrue(any(item["code"]=="soh_evidence_needed" for item in result["guidance"]))

    def test_valid_soh_requires_update_timestamp_and_staleness_is_separate(self):
        self.install()
        self.soh(soh_bms_pct=91,soh_estimate_valid=True,soh_capacity_updates=1,
                 soh_last_update_s=10,soh_estimation_status="valid_hold")
        valid=analyze_public_csv(self.team)["soh"]
        self.assertEqual(valid["status"],"valid")
        self.assertEqual(valid["value_pct"],91)
        stale=analyze_public_csv(self.team,thresholds={"soh_stale_after_s":5})["soh"]
        self.assertEqual(stale["status"],"stale")
        self.assertEqual(stale["age_since_update_s"],10)
        self.soh(soh_estimate_valid=True,soh_last_update_s=30)
        self.assertIsNone(analyze_public_csv(self.team)["soh"]["value_pct"])

    def test_monotone_curve_can_be_candidate_but_never_paper_ready(self):
        times=tuple(range(7))
        pack=self.pack(times=times,currents=(5,)*7,socs=(60,)*7,temperatures=(25,)*7)
        self.install(pack,self.cells(pack,volts=[4.1-.02*i for i in times]))
        result=analyze_public_csv(self.team)
        groups={item["name"]:item for item in result["feature_readiness"]["groups"]}
        self.assertEqual(sum(item["count"] for item in groups.values()),15)
        self.assertEqual(groups["Qdlin"]["status"],"conditional")
        self.assertEqual(groups["dQ/dV"]["status"],"conditional")
        self.assertFalse(result["feature_readiness"]["paper_ready"])
        self.assertFalse(result["model_scope"]["rul_prediction_available"])
        self.assertNotIn("features",result)

    def test_regeneration_splits_curves_and_nonmonotone_voltage_blocks_derivative(self):
        pack=self.pack(times=tuple(range(7)),currents=(5,5,5,-2,5,5,5),
                       socs=(60,)*7,temperatures=(25,)*7)
        self.install(pack)
        result=analyze_public_csv(self.team)
        self.assertEqual(result["feature_readiness"]["discharge_screening"]["continuous_discharge_segments"],2)
        groups={item["name"]:item for item in result["feature_readiness"]["groups"]}
        self.assertEqual(groups["Qdlin"]["status"],"blocked")
        pack=self.pack(times=tuple(range(7)),currents=(5,)*7,socs=(60,)*7,temperatures=(25,)*7)
        self.install(pack,self.cells(pack,volts=(4.1,4.08,4.06,4.07,4.03,4.00,3.98)))
        groups={item["name"]:item for item in analyze_public_csv(self.team)["feature_readiness"]["groups"]}
        self.assertEqual(groups["Qdlin"]["status"],"conditional")
        self.assertEqual(groups["dQ/dV"]["status"],"blocked")

    def test_cell_coverage_mismatch_blocks_feature_screening(self):
        pack=self.install()
        cells=self.cells(pack)[:-2]
        self.csv("cell_vit.csv",cells)
        result=analyze_public_csv(self.team)
        self.assertEqual(result["feature_readiness"]["overall"],"blocked")
        self.assertIn("cell_observation_coverage",{item["code"] for item in result["quality"]["issues"]})

    def test_middle_cell_time_mismatch_blocks_even_with_equal_count_and_endpoints(self):
        pack=self.pack()
        cells=self.cells(pack)
        for row in cells:
            if row["cell_id"] != 1:
                continue
            if row["timestamp_s"] == 10:
                row.update(timestamp_s=9,interval_s=9)
            elif row["timestamp_s"] == 20:
                row["interval_s"]=11
        self.install(pack,cells)
        result=analyze_public_csv(self.team)
        self.assertEqual(result["feature_readiness"]["overall"],"blocked")
        self.assertIn("cell_observation_coverage",{item["code"] for item in result["quality"]["issues"]})

    def test_unreadable_public_encoding_preserves_sources_and_returns_diagnostic(self):
        self.install()
        original=(self.team/"cell_vit.csv").read_bytes()
        (self.team/"obd_timeseries.csv").write_bytes(b"\xff\xfeinvalid")
        result=write_observation_analysis(self.team)
        self.assertEqual(result["quality"]["status"],"invalid")
        self.assertEqual(result["quality"]["issues"][0]["code"],"public_input_unreadable")
        self.assertIsNone(result["soh"]["value_pct"])
        self.assertEqual(original,(self.team/"cell_vit.csv").read_bytes())

    def test_hidden_truth_is_not_read_and_public_sources_are_unchanged(self):
        self.install(); self.soh()
        private=self.root/"private";private.mkdir()
        (private/"aging_truth.json").write_text("not even JSON",encoding="utf-8")
        before={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in self.team.iterdir()}
        first=write_observation_analysis(self.team)
        (private/"aging_truth.json").write_text('{"actual_capacity":0.1,"future_rul":3}',encoding="utf-8")
        second=analyze_public_csv(self.team)
        self.assertEqual(first,second)
        self.assertEqual(before,{name:hashlib.sha256((self.team/name).read_bytes()).hexdigest() for name in before})
        self.assertNotIn("aging_truth.json",first["source_files"])

    def test_fleet_readiness_csv_retains_ids_without_expanding_obd_columns(self):
        pack=self.pack()
        for row in pack: row.update(vehicle_id="EV-001",battery_id="test_1")
        self.install(pack)
        before=(self.team/"obd_timeseries.csv").read_bytes()
        result=write_observation_analysis(self.team)
        self.assertEqual(result["identity"]["vehicle_id"],"EV-001")
        with (self.team/"input_readiness.csv").open(encoding="utf-8-sig",newline="") as handle:
            rows=list(csv.DictReader(handle))
        self.assertEqual(len(rows),5)
        self.assertTrue(all(row["battery_id"]=="test_1" for row in rows))
        self.assertEqual(before,(self.team/"obd_timeseries.csv").read_bytes())


if __name__=="__main__":
    unittest.main()
