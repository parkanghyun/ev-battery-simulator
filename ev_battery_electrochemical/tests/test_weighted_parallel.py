"""Fast conservation/transaction tests; these are not DFN physical validation."""
import copy
import math
import unittest

import numpy as np
from scipy.optimize import brentq

from echem.engine import StepRejectedError
from echem.weighted_parallel import WeightedParallelPack


class AnalyticCell:
    """Independent cell with an analytically known end-voltage function."""
    def __init__(self, ocv=3.8, resistance=.025, capacity=5., temperature=25.,
                 soc=.6, cubic=0., soc_voltage_slope=0.):
        self.ocv, self.resistance = ocv, resistance
        self.capacity, self.cubic = capacity, cubic
        self.soc_voltage_slope = soc_voltage_slope
        self.fail_preview = self.fail_commit = False
        self.nonfinite_heat = False
        self.commit_voltage_offset = 0.
        self.s = dict(time_s=0., cell_current_a=0., voltage_v=ocv,
                      temperature_c=temperature, reference_soc=soc,
                      nominal_capacity_ah=capacity,
                      counters=dict(accepted_steps=0, net_discharge_ah=0.,
                                    discharge_ah=0., charge_ah=0., throughput_ah=0.))

    @property
    def state(self):
        return copy.deepcopy(self.s)

    def runtime_snapshot(self):
        return copy.deepcopy(self.s)

    def restore_runtime(self, saved):
        self.s = copy.deepcopy(saved)

    def preview_step(self, dt, current, boundary, *, capacity_retention=1., extra_resistance_ohm=0.):
        if self.fail_preview:
            raise StepRejectedError("injected preview failure")
        result = self.state
        result["time_s"] += dt
        result["cell_current_a"] = current
        result["reference_soc"] -= current * dt / (3600 * self.capacity * capacity_retention)
        result["voltage_v"] = (self.ocv + self.soc_voltage_slope * (result["reference_soc"] - .6)
            - (self.resistance + extra_resistance_ohm) * current - self.cubic * current**3)
        result["temperature_c"] += dt * (current**2 * self.resistance
            - .1 * (self.s["temperature_c"] - boundary)) / 100
        counters = result["counters"]
        ah = current * dt / 3600
        counters["accepted_steps"] += 1
        counters["net_discharge_ah"] += ah
        counters["discharge_ah"] += max(ah, 0)
        counters["charge_ah"] += max(-ah, 0)
        counters["throughput_ah"] += abs(ah)
        mean_t = (self.s["temperature_c"] + result["temperature_c"]) / 2
        return dict(owner=self, start=self.state, state=result,
                    mean_heat_to_boundary_w=(float("nan") if self.nonfinite_heat else .1 * (mean_t-boundary)))

    def preview_state(self, candidate):
        if candidate["owner"] is not self or candidate["start"] != self.s:
            raise ValueError("stale or foreign candidate")
        return copy.deepcopy(candidate["state"])

    def commit_preview(self, candidate):
        self.s = self.preview_state(candidate)
        self.s["voltage_v"] += self.commit_voltage_offset
        if self.fail_commit:
            raise StepRejectedError("injected commit failure after mutation")
        return self.state


class WeightedParallelTests(unittest.TestCase):
    def assert_physical_unchanged(self, pack, saved):
        self.assertEqual(pack.runtime_snapshot()["cells"], saved["cells"])
        self.assertEqual(pack.runtime_snapshot()["scalars"], saved["scalars"])
        np.testing.assert_array_equal(pack.runtime_snapshot()["currents"], saved["currents"])
        self.assertEqual(pack.runtime_snapshot()["diagnostics"], saved["diagnostics"])

    def test_unequal_weight_linear_solution_has_analytic_common_voltage(self):
        ocv = np.array([3.8, 3.76, 3.82])
        resistance = np.array([.02, .03, .04])
        weights = np.array([3, 7, 22])
        target = 40.
        expected_v = (sum(weights*ocv/resistance)-target)/sum(weights/resistance)
        expected_i = (ocv-expected_v)/resistance
        pack = WeightedParallelPack([AnalyticCell(v, r) for v,r in zip(ocv,resistance)], weights)
        result = pack.step_current(5, target)
        np.testing.assert_allclose(result["currents_a"], expected_i, atol=1e-7, rtol=0)
        self.assertAlmostEqual(result["pack_voltage_v"], expected_v, places=8)
        self.assertLess(result["common_voltage_residual_v"], 1e-6)
        self.assertLess(result["kcl_residual_a"], 1e-7)
        self.assertEqual(result["represented_physical_cells"],32)
        self.assertEqual(result["independently_solved_cells"],3)

    def test_zero_pack_current_can_charge_one_group_while_discharging_another(self):
        pack = WeightedParallelPack([AnalyticCell(3.8,.02),AnalyticCell(3.75,.03)],[16,16])
        result = pack.step_current(10,0)
        np.testing.assert_allclose(result["currents_a"],[1.,-1.],atol=1e-7,rtol=0)
        self.assertAlmostEqual(result["pack_current_a"],0,places=8)
        self.assertEqual(result["cumulative_discharge_ah"],0)
        self.assertEqual(result["cumulative_charge_ah"],0)
        self.assertAlmostEqual(result["weighted_cell_discharge_ah"],16*10/3600)
        self.assertAlmostEqual(result["weighted_cell_charge_ah"],16*10/3600)
        self.assertAlmostEqual(result["weighted_cell_throughput_ah"],32*10/3600)

    def test_weighted_heat_temperature_soc_capacity_and_terminal_counters(self):
        cells=[AnalyticCell(3.8,.02,capacity=4.,temperature=20.,soc=.5),
               AnalyticCell(3.8,.02,capacity=6.,temperature=30.,soc=.7)]
        pack=WeightedParallelPack(cells,[8,24])
        result=pack.step_current(12,32,boundary_temperatures_c=[15.,25.])
        end_t=[20+12*(.02-.5)/100,30+12*(.02-.5)/100]
        expected_heat=sum(w*.1*((start+end)/2-boundary)
            for w,start,end,boundary in zip([8,24],[20,30],end_t,[15,25]))
        self.assertAlmostEqual(result["mean_heat_to_boundary_w"],expected_heat)
        self.assertAlmostEqual(result["temperature_c"],(8*end_t[0]+24*end_t[1])/32)
        self.assertAlmostEqual(result["soc_reference_pct"],100*(8*(.5-12/(3600*4))+24*(.7-12/(3600*6)))/32)
        self.assertAlmostEqual(result["nominal_pack_capacity_ah"],176)
        self.assertAlmostEqual(result["cumulative_discharge_ah"],32*12/3600)
        charged=pack.step_current(6,-16)
        self.assertAlmostEqual(charged["cumulative_discharge_ah"],32*12/3600)
        self.assertAlmostEqual(charged["cumulative_charge_ah"],16*6/3600)

    def test_nonlinear_dynamic_voltage_matches_independent_scalar_root(self):
        cells=[AnalyticCell(3.82,.02,cubic=.006,soc_voltage_slope=.8),
               AnalyticCell(3.76,.04,cubic=.002,soc_voltage_slope=1.2)]
        pack=WeightedParallelPack(cells,[9,23],max_iterations=30)
        for target in [40.,-25.,0.,65.]:
            dt=20.
            initial=[cell.state for cell in cells]
            def v(j,current):
                cell=cells[j]
                soc=initial[j]["reference_soc"]-current*dt/(3600*cell.capacity)
                return cell.ocv+cell.soc_voltage_slope*(soc-.6)-cell.resistance*current-cell.cubic*current**3
            current_a=brentq(lambda ia:v(0,ia)-v(1,(target-9*ia)/23),-10,10)
            current_b=(target-9*current_a)/23
            result=pack.step_current(dt,target)
            np.testing.assert_allclose(result["currents_a"],[current_a,current_b],atol=3e-5,rtol=0)
            self.assertLess(result["common_voltage_residual_v"],1e-6)
            self.assertLess(abs(9*result["currents_a"][0]+23*result["currents_a"][1]-target),1e-7)
        self.assertEqual(pack.accepted_steps,4)
        self.assertEqual([cell.state["counters"]["accepted_steps"] for cell in cells],[4,4])

    def test_steep_monotone_current_sigmoid_survives_charge_to_rest(self):
        class SigmoidCell(AnalyticCell):
            def preview_step(self,dt,current,boundary,**kwargs):
                candidate=super().preview_step(dt,current,boundary,**kwargs)
                candidate["state"]["voltage_v"]-=.015*np.tanh(current/.001)
                return candidate
        cells=[SigmoidCell(3.8+offset,.025+r) for offset,r in
               [(-.008,0.),(-.003,.002),(.002,.004),(.009,.007)]]
        pack=WeightedParallelPack(cells,[8,8,8,8])
        pack.step_current(5,-48.)
        result=pack.step_current(5,0.)
        self.assertLess(result["common_voltage_residual_v"],1e-6)
        self.assertLess(result["kcl_residual_a"],1e-7)
        self.assertGreater(max(result["currents_a"]),0)
        self.assertLess(min(result["currents_a"]),0)
        self.assertEqual(pack.accepted_steps,2)

    def test_mixed_steep_sigmoids_with_unequal_weights_remain_stable_at_rest(self):
        class SigmoidCell(AnalyticCell):
            def __init__(self,*args,amplitude,width,**kwargs):
                super().__init__(*args,**kwargs)
                self.amplitude,self.width=amplitude,width
            def preview_step(self,dt,current,boundary,**kwargs):
                candidate=super().preview_step(dt,current,boundary,**kwargs)
                candidate["state"]["voltage_v"]-=self.amplitude*np.tanh(current/self.width)
                return candidate
        cells=[SigmoidCell(v,r,amplitude=a,width=b,soc_voltage_slope=.8)
            for v,r,a,b in [(3.81,.04,.045,.0002),(3.8,.03,.02,.0006),
                            (3.79,.025,.025,.001),(3.82,.03,.03,.003)]]
        pack=WeightedParallelPack(cells,[1,10,10,11])
        for target in [48.,160.,-48.,0.,0.]:
            result=pack.step_current(5,target)
            self.assertLess(result["common_voltage_residual_v"],1e-6)
            self.assertLess(result["kcl_residual_a"],1e-7)
        self.assertEqual(pack.accepted_steps,5)

    def test_preview_and_partially_completed_commit_failures_restore_peers(self):
        for phase in ["preview","commit"]:
            with self.subTest(phase=phase):
                cells=[AnalyticCell(3.8,.02),AnalyticCell(3.75,.03)]
                pack=WeightedParallelPack(cells,[16,16])
                pack.step_current(2,32)
                saved=pack.runtime_snapshot()
                setattr(cells[-1],f"fail_{phase}",True)
                with self.assertRaises(StepRejectedError):pack.step_current(3,-20)
                self.assert_physical_unchanged(pack,saved)
                setattr(cells[-1],f"fail_{phase}",False)
                self.assertEqual(pack.step_current(3,-20)["time_s"],5)

    def test_infeasible_voltage_distribution_rejects_without_mutation(self):
        pack=WeightedParallelPack([AnalyticCell(4.,.01),AnalyticCell(3.,.01)],
                                  [16,16],max_abs_cell_current_a=1)
        saved=pack.runtime_snapshot()
        with self.assertRaises(StepRejectedError):pack.step_current(3,0)
        self.assert_physical_unchanged(pack,saved)

    def test_nonfinite_heat_and_changed_commit_voltage_reject_transaction(self):
        for property_name,value in [("nonfinite_heat",True),("commit_voltage_offset",.01)]:
            cells=[AnalyticCell(),AnalyticCell()]
            pack=WeightedParallelPack(cells,[16,16])
            saved=pack.runtime_snapshot()
            setattr(cells[-1],property_name,value)
            with self.subTest(property_name=property_name),self.assertRaises(StepRejectedError):
                pack.step_current(1,32)
            self.assert_physical_unchanged(pack,saved)

    def test_scalar_and_vector_inputs_have_same_physics_and_no_aliases(self):
        def build():return WeightedParallelPack([AnalyticCell(),AnalyticCell()],[4,28])
        a,b=build(),build()
        left=a.step_current(20,32,capacity_retention=.8,extra_resistance_ohm=.002,boundary_temperatures_c=10)
        right=b.step_current(20,32,capacity_retention=[.8,.8],extra_resistance_ohm=[.002,.002],boundary_temperatures_c=[10,10])
        for key in ["pack_voltage_v","temperature_c","soc_reference_pct","currents_a"]:
            self.assertEqual(left[key],right[key])
        left["cells"][0]["counters"]["accepted_steps"]=999
        left["currents_a"][0]=999
        self.assertEqual(a.state["cells"][0]["counters"]["accepted_steps"],1)
        self.assertLess(a.state["currents_a"][0],2)

    def test_invalid_configuration_and_step_inputs_preserve_state(self):
        for weights in [[0,32],[1.5,30.5],[True,31],[1],[-1,33]]:
            with self.subTest(weights=weights),self.assertRaises(ValueError):
                WeightedParallelPack([AnalyticCell(),AnalyticCell()],weights)
        cell=AnalyticCell()
        with self.assertRaises(ValueError):WeightedParallelPack([cell,cell])
        different=AnalyticCell();different.s["time_s"]=1
        with self.assertRaises(ValueError):WeightedParallelPack([cell,different])
        nonfinite=AnalyticCell();nonfinite.s["cell_current_a"]=float("nan")
        with self.assertRaises(ValueError):WeightedParallelPack([nonfinite])
        pack=WeightedParallelPack([AnalyticCell(),AnalyticCell()],[16,16],max_abs_cell_current_a=2)
        saved=pack.runtime_snapshot()
        for args,kw in [((0,0),{}),((1,float("nan")),{}),((1,65),{}),((1,0),{"capacity_retention":[1]}),
                        ((1,0),{"capacity_retention":.05}),((1,0),{"extra_resistance_ohm":-.1}),
                        ((1,0),{"boundary_temperatures_c":-274})]:
            with self.subTest(args=args,kw=kw),self.assertRaises(ValueError):pack.step_current(*args,**kw)
            self.assert_physical_unchanged(pack,saved)


if __name__=="__main__":unittest.main()
