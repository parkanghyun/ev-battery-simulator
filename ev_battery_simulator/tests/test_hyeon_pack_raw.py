import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from tools.export_hyeon_pack_raw import export_pack_raw,FIELDS


class PackRawTests(unittest.TestCase):
    def setUp(self):
        self.tmp=TemporaryDirectory();self.root=Path(self.tmp.name);self.team=self.root/'team';self.team.mkdir()
        self.rows=[]
        for cid,status,start in [(0,'conditioning',0),(2,'completed',1),(3,'incomplete',2),(4,'completed',3)]:
            self.rows.extend([dict(vehicle_id='EV-A',cycle_id=cid,timestamp_s=start,interval_s=0,pack_voltage_v=400,pack_current_a=0,module_01_temperature_c=20,module_02_temperature_c=24),
                              dict(vehicle_id='EV-A',cycle_id=cid,timestamp_s=start+1,interval_s=1,pack_voltage_v=399,pack_current_a=-10,module_01_temperature_c=22,module_02_temperature_c=26)])
        self.summaries=[dict(vehicle_id='EV-A',cycle_id=c,status=s,start_timestamp_s=t,end_timestamp_s=t+1) for c,s,t in [(0,'conditioning',0),(2,'completed',1),(3,'incomplete',2),(4,'completed',3)]]
        self.write()

    def tearDown(self):self.tmp.cleanup()

    def write(self):
        for filename,rows in [('obd_timeseries.csv',self.rows),('cycle_summary.csv',self.summaries)]:
            with (self.team/filename).open('w',encoding='utf-8',newline='') as f:
                w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

    def test_pack_values_are_not_divided_and_incomplete_cycles_are_excluded(self):
        m=export_pack_raw(self.team,self.root/'result')
        with (self.root/'result/raw_input.csv').open(encoding='utf-8-sig') as f:
            r=csv.DictReader(f);self.assertEqual(r.fieldnames,FIELDS);rows=list(r)
        self.assertEqual([int(r['cycle_id']) for r in rows],[2,2,4,4])
        self.assertEqual(float(rows[1]['voltage_v']),399);self.assertEqual(float(rows[1]['current_a']),-10)
        self.assertEqual(float(rows[1]['temperature_c']),24)
        self.assertEqual(m['rows'],4);self.assertEqual(m['excluded_preparation_or_noncompleted_rows'],4)
        self.assertFalse(m['preprocessor_code_executed'])

    def test_explicit_sign_conversion_is_reversible(self):
        export_pack_raw(self.team,self.root/'result',current_sign='charge_positive')
        with (self.root/'result/raw_input.csv').open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
        self.assertEqual(float(rows[1]['current_a']),10)

    def test_cycle_boundaries_with_same_clock_are_preserved(self):
        self.rows=self.rows[2:4]+self.rows[6:];self.rows[2]['timestamp_s']=2;self.rows[3]['timestamp_s']=3
        self.summaries=[self.summaries[1],dict(self.summaries[3],start_timestamp_s=2,end_timestamp_s=3)];self.write()
        m=export_pack_raw(self.team,self.root/'result');self.assertEqual(m['rows'],4)

    def test_ordinary_drive_cannot_be_fabricated_into_a_cycle(self):
        (self.team/'cycle_summary.csv').unlink()
        with self.assertRaisesRegex(ValueError,'never invent'):export_pack_raw(self.team,self.root/'result')

    def test_identity_conflict_is_rejected(self):
        with self.assertRaisesRegex(ValueError,'conflicts'):export_pack_raw(self.team,self.root/'result',vehicle_id='other')

    def test_truncated_completed_cycle_is_rejected(self):
        self.rows=self.rows[:-1];self.write()
        with self.assertRaisesRegex(ValueError,'truncated'):export_pack_raw(self.team,self.root/'result')
        self.assertFalse((self.root/'result/raw_input.csv').exists())

    def test_missing_temperature_does_not_use_extremes_midpoint(self):
        for r in self.rows:
            del r['module_01_temperature_c'];del r['module_02_temperature_c'];r['battery_temp_max_c']=25;r['battery_temp_min_c']=20
        self.write()
        with self.assertRaisesRegex(ValueError,'temperature'):export_pack_raw(self.team,self.root/'result')

    def test_invalid_or_duplicate_time_is_rejected(self):
        self.rows[3]['timestamp_s']=1;self.write()
        with self.assertRaisesRegex(ValueError,'time'):export_pack_raw(self.team,self.root/'result')


if __name__=='__main__':unittest.main()
