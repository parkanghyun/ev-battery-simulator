"""Pure grouping/assessment invariants; no electrochemical integration."""
import copy
import importlib.util
from pathlib import Path
import unittest

import numpy as np


SCRIPT=Path(__file__).resolve().parents[1]/"tools/compare_m50t_grouping.py"
spec=importlib.util.spec_from_file_location("m50t_grouping_study",SCRIPT)
study=importlib.util.module_from_spec(spec)
spec.loader.exec_module(study)


class GroupingTests(unittest.TestCase):
    def source(self):
        return {"cells":[dict(cell_id=f"M{i+1:02d}",capacity_ah=4.5+.03*i,
                              dcir_ohm=.025+.0003*i) for i in range(19)]}

    def test_population_is_repeatable_and_preserves_measured_source_identity(self):
        source=self.source()
        before=copy.deepcopy(source)
        case={"temperature_c":25.}
        a=study.population(source,case)
        self.assertEqual(a,study.population(source,case))
        self.assertEqual(source,before)
        self.assertEqual(len(a),32)
        self.assertEqual(len({c["physical_cell_id"] for c in a}),32)
        self.assertEqual({c["source_cell_id"] for c in a},{c["cell_id"] for c in source["cells"]})
        lookup={c["cell_id"]:c for c in source["cells"]}
        mean_capacity=np.mean([c["capacity_ah"] for c in source["cells"]])
        min_resistance=min(c["dcir_ohm"] for c in source["cells"])
        for cell in a:
            measured=lookup[cell["source_cell_id"]]
            self.assertAlmostEqual(cell["capacity_scale"],measured["capacity_ah"]/mean_capacity)
            self.assertAlmostEqual(cell["extra_resistance_ohm"],measured["dcir_ohm"]-min_resistance)

    def test_all_groups_partition_population_and_protect_declared_extremes(self):
        cells=study.population(self.source(),{"temperature_c":40.,"retention":.85,"aged_stress":True})
        weakest=min(range(32),key=lambda j:cells[j]["capacity_scale"]*cells[j]["retention"])
        coldest=min(range(32),key=lambda j:cells[j]["initial_temperature_c"])
        hottest=max(range(32),key=lambda j:cells[j]["initial_temperature_c"])
        for count in [2,4,8,32]:
            with self.subTest(count=count):
                groups=study.group_population(cells,count)
                self.assertEqual(len(groups),count)
                self.assertEqual(sorted(j for group in groups for j in group),list(range(32)))
                self.assertTrue(all(groups))
                self.assertIn([weakest],groups)
                if count>=4:
                    self.assertIn([coldest],groups)
                    self.assertIn([hottest],groups)
                self.assertEqual(groups,study.group_population(cells,count))

    def test_group_means_preserve_weighted_nominal_and_retained_capacity(self):
        cells=study.population(self.source(),{"temperature_c":40.,"retention":.85,"aged_stress":True})
        # Construct explicit correlation so mean(q)*mean(retention) is wrong.
        for j,cell in enumerate(cells):cell["retention"] = .65+.3*j/31
        for count in [2,4,8,32]:
            groups=study.group_population(cells,count)
            reps=study.representatives(cells,groups)
            weights=[len(group) for group in groups]
            for key in ["capacity_scale","extra_resistance_ohm","initial_temperature_c","boundary_c"]:
                self.assertAlmostEqual(sum(c[key] for c in cells),sum(w*r[key] for w,r in zip(weights,reps)),places=12)
            self.assertAlmostEqual(sum(c["capacity_scale"]*c["retention"] for c in cells),
                sum(w*r["capacity_scale"]*r["retention"] for w,r in zip(weights,reps)),places=12)

    def test_identical_cells_still_form_exact_requested_number_of_groups(self):
        cell=dict(capacity_scale=1.,extra_resistance_ohm=0.,retention=1.,
                  initial_temperature_c=25.,boundary_c=25.)
        cells=[dict(cell,physical_cell_id=j+1) for j in range(32)]
        for count in [2,4,8]:
            groups=study.group_population(cells,count)
            self.assertEqual(len(groups),count)
            self.assertEqual(sorted(j for group in groups for j in group),list(range(32)))

    def test_eight_or_more_groups_never_average_distinct_pilot_thermal_zones(self):
        for case in [{"temperature_c":25.},
                     {"temperature_c":40.,"retention":.85,"aged_stress":True}]:
            cells=study.population(self.source(),case)
            for count in [8,9,12]:
                with self.subTest(case=case,count=count):
                    metadata={}
                    groups=study.group_population(cells,count,metadata=metadata)
                    self.assertEqual(len(groups),count)
                    self.assertEqual(sorted(j for members in groups for j in members),list(range(32)))
                    for members in groups:
                        self.assertEqual(len({(cells[j]["initial_temperature_c"],cells[j]["boundary_c"])
                                              for j in members}),1)
                    self.assertTrue(metadata["thermal_strata_preserved"])
                    self.assertFalse(metadata["thermal_budget_fallback"])
                    self.assertEqual(metadata["mixed_thermal_groups"],0)
                    reps=study.representatives(cells,groups)
                    self.assertAlmostEqual(sum(c["capacity_scale"]*c["retention"] for c in cells),
                        sum(len(group)*rep["capacity_scale"]*rep["retention"]
                            for group,rep in zip(groups,reps)),places=12)

    def test_thermal_constraint_uses_boundary_temperature_as_well_as_initial(self):
        cells=study.population(self.source(),{"temperature_c":25.})
        for cell in cells:cell["initial_temperature_c"]=25.
        metadata={}
        groups=study.group_population(cells,8,metadata=metadata)
        self.assertTrue(metadata["thermal_strata_preserved"])
        for members in groups:
            self.assertEqual(len({cells[j]["boundary_c"] for j in members}),1)

    def test_too_many_thermal_zones_warn_and_disclose_fallback(self):
        cells=study.population(self.source(),{"temperature_c":25.})
        for j,cell in enumerate(cells):
            cell["initial_temperature_c"]=20.+j/10
            cell["boundary_c"]=25.+j/20
        metadata={}
        with self.assertWarnsRegex(RuntimeWarning,"exceed the representative budget"):
            groups=study.group_population(cells,8,metadata=metadata)
        self.assertEqual(len(groups),8)
        self.assertEqual(sorted(j for members in groups for j in members),list(range(32)))
        self.assertTrue(metadata["thermal_budget_fallback"])
        self.assertFalse(metadata["thermal_strata_preserved"])
        self.assertGreater(metadata["mixed_thermal_groups"],0)

    def result(self, *, times=(5.,10.,15.), stop="profile_complete", error=None):
        records=[]
        for t in times:
            records.append(dict(timestamp_s=t,voltage_v=3.8,temperature_c=25.,max_temperature_c=26.,
                                min_soc_cc_reference_pct=60.-t/100,branch_currents_a=[1.]*32,
                                branch_temperatures_c=[26.]+[25.]*31,
                                branch_soc_cc_reference_pct=[60.-t/100]*32,
                                discharge_energy_wh=t*.04))
        return dict(records=records,error=error,stop_reason=stop,
                    elapsed_simulation_s=times[-1] if times else 0.,integration_seconds=2.)

    def test_comparison_uses_worst_physical_branch_error_not_pack_average_only(self):
        full=self.result()
        reduced=copy.deepcopy(full)
        reduced["records"][1]["branch_currents_a"][0]=1.6
        reduced["records"][1]["branch_currents_a"][1]=.4
        metrics=study.compare(full,reduced,study.declaration()["engineering_thresholds_not_standards"])
        self.assertAlmostEqual(metrics["max_voltage_error_v"],0)
        self.assertAlmostEqual(metrics["max_physical_current_error_a"],.6)
        self.assertFalse(metrics["passed"])
        self.assertFalse(metrics["checks"]["max_physical_current_error_a"])

    def test_cutoff_mismatch_and_time_error_cannot_pass(self):
        thresholds=study.declaration()["engineering_thresholds_not_standards"]
        a=self.result(times=(5.,10.),stop="low_voltage_cutoff")
        b=self.result(times=(5.,10.,15.),stop="profile_complete")
        self.assertFalse(study.compare(a,b,thresholds)["passed"])
        b=self.result(times=(5.,10.,15.,20.),stop="low_voltage_cutoff")
        self.assertFalse(study.compare(a,b,thresholds)["passed"])
        b=self.result(times=(5.,10.,15.),stop="low_voltage_cutoff")
        metrics=study.compare(a,b,thresholds)
        self.assertTrue(metrics["cutoff_exercised"])
        self.assertEqual(metrics["cutoff_time_error_s"],5.)

    def test_individual_temperature_error_cannot_hide_behind_same_mean_and_maximum(self):
        full=self.result()
        reduced=copy.deepcopy(full)
        full["records"][1]["branch_temperatures_c"][:2]=[26.,25.]
        reduced["records"][1]["branch_temperatures_c"][:2]=[25.,26.]
        metrics=study.compare(full,reduced,study.declaration()["engineering_thresholds_not_standards"])
        self.assertAlmostEqual(metrics["max_individual_temperature_error_c"],1.)
        self.assertFalse(metrics["passed"])
        self.assertFalse(metrics["checks"]["max_temperature_error_c"])

    def test_failures_and_missing_data_never_count_as_comparison_pass(self):
        thresholds=study.declaration()["engineering_thresholds_not_standards"]
        for full,reduced in [(self.result(error="solver failure"),self.result()),
                             (self.result(),self.result(error="solver failure")),
                             (self.result(times=()),self.result())]:
            self.assertFalse(study.compare(full,reduced,thresholds)["passed"])
        b=self.result();b["records"][1]["timestamp_s"]+=1
        with self.assertRaises(ValueError):study.compare(self.result(),b,thresholds)


if __name__=="__main__":unittest.main()
