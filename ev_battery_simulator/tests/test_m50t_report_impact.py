"""Representative multiplicity and report wording; no physical solve."""
import copy
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from evsim.config import ROOT, read_config
from evsim.impact import _cell_exposure
from evsim.report import write_report


class M50TReportImpactTests(unittest.TestCase):
    def test_exposure_weights_unequal_representative_sizes(self):
        result=dict(config={"battery":{"parameter_set":"M50T_COMPOSITE_DFN_RESEARCH"}},
                    observations=[dict(timestamp_s=1)],
                    cell_samples=[[(3.8,2.,25.,60.),(3.8,6.,25.,60.)]],
                    cell_parameters=[dict(capacity_ah=5.,represented_physical_cells=3),
                                     dict(capacity_ah=5.,represented_physical_cells=1)])
        value=_cell_exposure(result,[dict(timestamp_s=1,interval_s=1)],1)
        self.assertAlmostEqual(value[0],12.)
        self.assertAlmostEqual(value[1],math.sqrt(.48))
        self.assertEqual(value[2],"weighted_representative_samples")
        bad=copy.deepcopy(result)
        del bad["cell_parameters"][0]["represented_physical_cells"]
        with self.assertRaises(ValueError):_cell_exposure(bad,[dict(timestamp_s=1,interval_s=1)],1)

    def test_report_is_m50t_and_does_not_claim_online_soh(self):
        config=read_config(ROOT/"configs/m50t_dfn.json")
        row=dict(timestamp_s=1.,pack_voltage_v=400.,pack_current_a=2.,soc_bms_pct=60.,
                 soc_display_pct=60.,battery_temp_max_c=25.,odometer_km=.1,
                 cumulative_charge_kwh=0.,cumulative_discharge_kwh=.001,soh_bms_pct=100.)
        result=dict(config=config,observations=[row],drive_events=[],
                    lifetime=dict(battery_id="M50T-001",total_age_days=.1,total_efc=.01))
        manifest=dict(status="completed",stop_reason="",series_voltage_groups=108,
                      parallel_cells=32,duration_s=1.,independent_pybamm_models=216,
                      aging=dict(reference_cell="Expt4_E"))
        with TemporaryDirectory() as folder:
            path=Path(folder)/"report.html"
            write_report(path,result,manifest)
            html=path.read_text(encoding="utf-8")
        self.assertIn("독립216개 DFN",html)
        self.assertIn("나머지10그룹은 대표 상태 하나를 공유",html)
        self.assertIn("실험적 근사",html)
        self.assertNotIn("독립864개 DFN",html)
        self.assertNotIn("직렬 평균화는 적용하지 않습니다",html)
        self.assertIn("미검증",html)
        self.assertIn("Expt4_E",html)
        self.assertIn("team_data/raw_input.csv",html)
        self.assertNotIn("E78",html)
        self.assertNotIn("team_data/soh_estimation.csv",html)
        self.assertNotIn("휴지 OCV로 추정",html)


if __name__ == "__main__":unittest.main()
