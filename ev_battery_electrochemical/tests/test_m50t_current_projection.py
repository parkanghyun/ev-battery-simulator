"""Independent constrained-root checks for the exact common-shift shortcut."""
import unittest

import numpy as np
from scipy.optimize import brentq

from echem.weighted_parallel import WeightedParallelPack
from test_weighted_parallel import AnalyticCell


class CurrentProjectionTests(unittest.TestCase):
    def test_projection_matches_independent_piecewise_root_for_random_bounds(self):
        rng=np.random.default_rng(901)
        weights=np.array([1,2,3,4,5,6,7,4])
        group=WeightedParallelPack([AnalyticCell() for _ in weights],weights,max_abs_cell_current_a=3.)
        for scale in (.02,1.,10.):
            for _ in range(15):
                currents=rng.normal(size=8)*scale;target=float(rng.uniform(-.99,.99)*weights.sum()*3.)
                alpha=brentq(lambda a:weights@np.clip(currents+a,-3.,3.)-target,
                             -3.-currents.max(),3.-currents.min(),xtol=1e-13)
                expected=np.clip(currents+alpha,-3.,3.)
                result=group._project_kcl(currents,target)
                np.testing.assert_allclose(result,expected,rtol=0,atol=6e-9)
                self.assertLessEqual(abs(weights@result-target),group.current_tolerance_a*.051)
                self.assertTrue(np.all(np.abs(result)<=3.))

    def test_zero_terminal_current_keeps_internal_circulating_currents(self):
        weights=np.array([8,24]);group=WeightedParallelPack([AnalyticCell(),AnalyticCell()],weights)
        currents=np.array([.03,-.01])
        np.testing.assert_array_equal(group._project_kcl(currents,0.),currents)
        self.assertGreater(group._project_kcl(currents,0.)[0],0.)
        self.assertLess(group._project_kcl(currents,0.)[1],0.)


if __name__=="__main__":unittest.main()
