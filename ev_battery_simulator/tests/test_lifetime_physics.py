"""Actual 216-cell PyBaMM traces test a measurement-only BMS capacity estimate.

These are synthetic diagnostic checks, not independent real-EV accuracy claims.
Only plant setup can access the chosen capacity/resistance aging state.
The BMS receives the ordinary observation layer's V/I/T sensor values.
"""
import os
os.environ.setdefault("PYBAMM_DISABLE_TELEMETRY","true")

import unittest
import numpy as np

from evsim.cell_pack import CellResolvedPack
from evsim.config import ROOT, read_config
from evsim.signals import ObservationLayer


def physical_diagnostic(capacity_retention, resistance_multiplier):
    config=read_config(ROOT/"configs/id3_realistic.json")
    config["lifetime"]={"enabled":True,"battery_id":"test_diagnostic_only","repeat_days":1}
    config["battery"]["initial_soc_pct"]=80
    config["battery"]["initial_temperature_c"]=20
    config["sensors"]["enabled"]=False
    pack=CellResolvedPack(config,progress=lambda _:None)
    # This is a controlled hidden plant condition, never an estimator input.
    pack.aging.states["q_loss_calendar"][:]=1-capacity_retention
    pack.aging.states["r_gain_calendar"][:]=resistance_multiplier-1
    pack.flush_aging()
    observer=ObservationLayer(config,pack)
    rest={"mode":"rest","name":"diagnostic_rest","ambient_temperature_c":20}
    observer.observe(pack,0,rest)
    time_s=0.
    loaded_soc_drop=None
    initial_true_soc=float(np.mean([cell["soc_pct"] for cell in pack.state["cells"]]))
    for mode,current,duration,interval in (("rest",0,7200,300),("drive",40,2520,60),("rest",0,7200,300)):
        phase={"mode":mode,"name":"diagnostic_"+mode,"ambient_temperature_c":20}
        remaining=duration
        while remaining>1e-8:
            dt=min(interval,remaining)
            pack.step(dt,current,20,mode=mode)
            time_s+=dt
            observer.observe(pack,time_s,phase,dt)
            remaining-=dt
        if mode=="drive":
            loaded_soc_drop=initial_true_soc-float(np.mean([cell["soc_pct"] for cell in pack.state["cells"]]))
    return {"diagnostic":observer.soh_estimator.snapshot(),
            "true_capacity_retention_pct":100*capacity_retention,
            "plant_mean_capacity_ah":float(np.mean(pack.capacities_ah)),
            "plant_resistance_multiplier":float(np.mean(pack.resistance_multiplier)),
            "loaded_physical_soc_drop_pp":loaded_soc_drop,
            "physical_cells":len(pack.state["cells"]),
            "observation_rows":len(observer.soh_records)}


class LifetimePhysicalObserverTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.faded=physical_diagnostic(.9,1.5)
        cls.resistive=physical_diagnostic(1.,1.5)

    def test_actual_aged_pack_capacity_is_observed_without_private_input(self):
        result=self.faded
        self.assertEqual(result["physical_cells"],216)
        self.assertAlmostEqual(result["plant_mean_capacity_ah"],70.2,places=8)
        self.assertAlmostEqual(result["plant_resistance_multiplier"],1.5,places=8)
        self.assertTrue(result["diagnostic"]["soh_estimate_valid"])
        self.assertAlmostEqual(result["diagnostic"]["soh_bms_pct"],90,delta=2)

    def test_resistance_increase_alone_is_not_reported_as_capacity_loss(self):
        result=self.resistive
        self.assertAlmostEqual(result["plant_mean_capacity_ah"],78,places=8)
        self.assertTrue(result["diagnostic"]["soh_estimate_valid"])
        self.assertAlmostEqual(result["diagnostic"]["soh_bms_pct"],100,delta=2)

    def test_aged_capacity_changes_physical_soc_response(self):
        # Equal 40A/2520s duty and identical resistance cause a larger SOC drop
        # when the actual pack capacity is 90%, independent of the BMS estimate.
        self.assertAlmostEqual(self.faded["loaded_physical_soc_drop_pp"]/
            self.resistive["loaded_physical_soc_drop_pp"],1/.9,delta=.015)


if __name__=="__main__":
    unittest.main()
