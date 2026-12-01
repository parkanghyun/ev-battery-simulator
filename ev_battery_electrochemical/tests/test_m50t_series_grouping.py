"""Initial archetype selection and complete nonuniform physical-ID coverage."""
import copy
import unittest

from echem.m50t_series_grouping import guarded_module3


def population(capacity=1.,resistance=.01,temperature=25.):
    return [dict(capacity_scale=capacity,retention=1.,extra_resistance_ohm=resistance,
                 initial_temperature_c=temperature) for _ in range(32)]


class SeriesGroupingTests(unittest.TestCase):
    def setUp(self):
        self.populations=[population() for _ in range(24)]
        self.socs=[.6]*24

    def test_each_module_keeps_two_singletons_and_ten_explicit_physical_ids(self):
        self.socs[4]=.4;self.socs[18]=.3
        self.populations[8]=population(resistance=.03)
        self.populations[21]=population(resistance=.04)
        plans,metadata=guarded_module3(self.populations,self.socs,2)
        self.assertEqual([p["source_physical_series_group_id"] for p in plans[:2]],[5,9])
        self.assertEqual([p["source_physical_series_group_id"] for p in plans[3:5]],[19,22])
        self.assertEqual([p["series_multiplicity"] for p in plans],[1,1,10]*2)
        covered=[j for p in plans for j in p["physical_series_group_ids"]]
        self.assertEqual(sorted(covered),list(range(1,25)))
        self.assertEqual(len(set(covered)),24)
        for p in plans:
            self.assertIn(p["source_physical_series_group_id"],p["physical_series_group_ids"])
            self.assertEqual(p["source_index"]+1,p["source_physical_series_group_id"])
            self.assertTrue(all((j-1)//12+1==p["module_id"] for j in p["physical_series_group_ids"]))
        self.assertIn("initial",metadata["selection_time"])
        self.assertIn("unknown",metadata["limitation"])

    def test_capacity_and_soc_both_determine_available_charge_guard(self):
        self.populations[2]=population(capacity=.9)
        self.socs[6]=.5
        plans,_=guarded_module3(self.populations[:12],self.socs[:12],1)
        self.assertEqual(plans[0]["source_physical_series_group_id"],7)
        self.socs[6]=.59
        plans,_=guarded_module3(self.populations[:12],self.socs[:12],1)
        self.assertEqual(plans[0]["source_physical_series_group_id"],3)

    def test_medoid_is_a_real_remaining_group_not_an_average(self):
        self.socs[:12]=[.2,.6,.6,.6,.6,.6,.6,.6,.6,.6,.6,.9]
        self.populations[1]=population(resistance=.1)
        original=copy.deepcopy(self.populations)
        plans,_=guarded_module3(self.populations,self.socs,2)
        self.assertNotEqual(plans[2]["source_index"],11)
        self.assertIn(plans[2]["source_physical_series_group_id"],plans[2]["physical_series_group_ids"])
        self.assertEqual(self.populations,original)
        self.assertEqual(guarded_module3(self.populations,self.socs,2)[0],plans)

    def test_bad_layout_or_nonphysical_metrics_are_rejected(self):
        with self.assertRaises(ValueError):guarded_module3(self.populations[:11],self.socs[:11],1)
        with self.assertRaises(ValueError):guarded_module3(self.populations,self.socs,True)
        for bad in (0.,1.,float("nan")):
            socs=self.socs.copy();socs[0]=bad
            with self.assertRaises(ValueError):guarded_module3(self.populations,socs,2)
        broken=copy.deepcopy(self.populations);broken[0][0]["capacity_scale"]=-1
        with self.assertRaises(ValueError):guarded_module3(broken,self.socs,2)


if __name__=="__main__":unittest.main()
