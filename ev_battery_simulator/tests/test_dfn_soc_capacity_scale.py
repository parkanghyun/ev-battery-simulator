"""SOC charge conservation must follow the supported parallel topology."""
import unittest
from evsim.battery import create_pack
from evsim.config import ROOT,read_config
from evsim.id3 import bms_data
from evsim.signals import ObservationLayer


class DFNSocCapacityScaleTests(unittest.TestCase):
    def test_one_and_two_parallel_packs_observe_their_actual_charge_transfer(self):
        drops={}
        for parallel in (1,2):
            c=read_config(ROOT/'configs/id3_dfn.json')
            c['battery'].update(series_groups=2,parallel_cells=parallel,modules=1,
                                initial_soc_pct=60,initial_temperature_c=20)
            c['sensors']['enabled']=False
            c.pop('lifetime',None)
            p=create_pack(c,progress=lambda _:None)
            layer=ObservationLayer(c,p)
            phase=dict(mode='drive',name='conservation',ambient_temperature_c=20)
            first=layer.observe(p,0,phase)
            p.step(1,10,20,mode='drive')
            last=layer.observe(p,1,phase,dt=1)
            expected_ah=10/3600
            self.assertAlmostEqual(last['cumulative_discharge_ah'],expected_ah,places=12)
            expected_soc_drop=100*expected_ah/(bms_data()['usable_capacity_ah']*parallel/2)
            drops[parallel]=first['soc_bms_pct']-last['soc_bms_pct']
            self.assertAlmostEqual(drops[parallel],expected_soc_drop,places=11)
        self.assertAlmostEqual(drops[1],2*drops[2],places=11)


if __name__=='__main__':unittest.main()
