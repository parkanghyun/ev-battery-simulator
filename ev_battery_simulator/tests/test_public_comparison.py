"""Exercise the paired publication path without running the battery solver."""
import csv
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock,patch

import compare_driving
from evsim.public_output import RAW_FIELDS


class PublicComparisonTests(unittest.TestCase):
    def test_paired_runs_publish_six_columns_with_distinct_scenario_ids(self):
        config=dict(scenario_id="selected",sensors=dict(enabled=True),vehicle={},
            phases=[dict(mode="drive",duration_s=1,drive_plan=[{}])])
        metrics={key:1. for key,*_ in compare_driving.METRICS}
        metrics["drive_minutes"]=1.
        def run(c,progress):
            current=5 if c["scenario_id"].endswith("_gentle_baseline") else 10
            rows=[dict(timestamp_s=t,mode="drive",odometer_km=t/100,
                pack_voltage_v=400-t,pack_current_a=current,soc_bms_pct=60-t,
                battery_temp_max_c=24,cell_voltage_min_v=3.7,
                module_01_temperature_c=20,module_02_temperature_c=24) for t in (0,1)]
            return dict(config=deepcopy(c),observations=rows,status="completed",stop_reason="",duration_s=1)
        def export(result,directory):
            team=directory/"team_data";team.mkdir(parents=True)
            with (team/"obd_timeseries.csv").open("w",encoding="utf-8-sig",newline="") as f:
                w=csv.DictWriter(f,fieldnames=list(result["observations"][0]));w.writeheader();w.writerows(result["observations"])
            manifest=dict(observation_rows=2,columns=len(result["observations"][0]),status="completed",
                battery_soc=dict(initial_bms_pct=60,final_bms_pct=59))
            (directory/"manifest.json").write_text(json.dumps(manifest),encoding="utf-8")
            (team/"metadata.json").write_text(json.dumps(manifest),encoding="utf-8")
            (directory/"report.html").write_text('<body><a href="team_data/obd_timeseries.csv">OBD</a></body>',encoding="utf-8")
        with TemporaryDirectory() as temp, \
             patch.object(compare_driving,"RouteProfile",return_value=Mock(duration_s=1)), \
             patch.object(compare_driving,"run_simulation",side_effect=run), \
             patch.object(compare_driving,"export_run",side_effect=export), \
             patch.object(compare_driving,"battery_impact",return_value=metrics):
            output=Path(temp)/"comparison"
            manifest=compare_driving.compare(config,output,progress=lambda _:None)
            self.assertEqual(manifest["columns"],6)
            self.assertEqual(manifest["observation_rows"],4)
            with (output/"team_data/raw_input.csv").open(encoding="utf-8-sig") as f:
                reader=csv.DictReader(f);self.assertEqual(tuple(reader.fieldnames),RAW_FIELDS);rows=list(reader)
            self.assertEqual([r["vehicle_id"] for r in rows],["baseline"]*2+["requested"]*2)
            self.assertEqual([r["timestamp_s"] for r in rows],["0","1","0","1"])
            self.assertEqual([float(r["current_a"]) for r in rows],[5,5,10,10])
            self.assertEqual([float(r["temperature_c"]) for r in rows],[20]*4)
            self.assertEqual([p.name for p in (output/"team_data").glob("*.csv")],["raw_input.csv"])
            self.assertTrue((output/"private/diagnostics/comparison.csv").exists())
            for identity in ("baseline","requested"):
                self.assertTrue((output/identity/"private/diagnostics/obd_timeseries.csv").exists())
                self.assertTrue((output/identity/"team_data/raw_input.csv").exists())
            html=(output/"report.html").read_text(encoding="utf-8")
            self.assertNotIn('href="team_data/comparison.csv"',html)
            self.assertNotIn('href="baseline/',html)
            self.assertIn('href="team_data/raw_input.csv"',html)


if __name__=="__main__":unittest.main()
