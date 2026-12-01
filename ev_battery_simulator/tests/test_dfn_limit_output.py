"""A normal DFN operating limit preserves accepted observations and counters."""
import unittest
from tests import test_dfn_flow_integration as flow_fixture
from evsim.config import validate_config
from evsim.simulator import run_simulation
from evsim.export import export_run


class DFNLimitOutputTests(unittest.TestCase):
    # Reuse only the small, isolated, actual-DFN fixture, not its parent tests.
    setUp=flow_fixture.DFNFlowIntegrationTests.setUp
    tearDown=flow_fixture.DFNFlowIntegrationTests.tearDown
    config=flow_fixture.DFNFlowIntegrationTests.config

    def test_low_soc_guard_exports_only_the_accepted_prefix(self):
        c=self.config()
        c["battery"].update(initial_soc_pct=11.00001,minimum_soc_pct=11)
        c["phases"]=c["phases"][:1]
        r=run_simulation(validate_config(c),progress=lambda _:None,history_db=self.db)
        self.assertEqual(r["status"],"stopped_at_limit")
        self.assertIn("Low SOC",r["stop_reason"])
        self.assertGreater(r["duration_s"],0)
        self.assertLess(r["duration_s"],3)
        self.assertEqual(r["observations"][-1]["timestamp_s"],r["duration_s"])
        self.assertEqual(r["final_checkpoint"]["elapsed_s"],r["duration_s"])
        self.assertEqual(r["final_checkpoint"]["pack"]["dfn"]["time_s"],r["duration_s"])
        self.assertEqual(r["final_checkpoint"]["completed_cycles"],0)
        self.assertFalse(r["cycle_completed"])
        export_run(r,self.folder/"limited_output")
        self.assertTrue((self.folder/"limited_output/team_data/obd_timeseries.csv").is_file())

    def test_infeasible_initial_power_does_not_advance_or_count_distance(self):
        c=self.config()
        c["battery"]["pack_max_discharge_a"]=1
        c["vehicle"]["auxiliary_power_w"]=100
        c["phases"]=c["phases"][:1]
        r=run_simulation(validate_config(c),progress=lambda _:None,history_db=self.db)
        self.assertEqual(r["status"],"stopped_at_limit")
        self.assertEqual(r["duration_s"],0)
        self.assertEqual(len(r["observations"]),1)
        self.assertEqual(r["final_checkpoint"]["elapsed_s"],0)
        self.assertEqual(r["final_checkpoint"]["completed_cycles"],0)
        self.assertEqual(r["observations"][-1]["odometer_km"],r["observations"][0]["odometer_km"])


if __name__=="__main__":unittest.main()
