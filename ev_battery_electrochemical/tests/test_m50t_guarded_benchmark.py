"""Independent benchmark mapping and synthetic-fault audit; no DFN integration."""
import copy
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"tools")]
import numpy as np
import m50t_benchmark_guarded_series as benchmark


class GuardedBenchmarkTests(unittest.TestCase):
    def test_proxy_expansion_retains_parallel_member_identity_and_series_ids(self):
        a,b,c,d={"voltage_v":1},{"voltage_v":2},{"voltage_v":3},{"voltage_v":4}
        result=dict(config=dict(series=3,parallel=4,parallel_representatives=2),zone_descriptors=[
            dict(physical_series_group_ids=[2],parallel_member_indices=[[0,2],[1,3]]),
            dict(physical_series_group_ids=[1,3],parallel_member_indices=[[0,1],[2,3]])])
        expanded=benchmark.expand_proxy(result,dict(cells=[a,b,c,d]))
        self.assertEqual(expanded,[c,c,d,d,a,b,a,b,c,c,d,d])
        self.assertIs(expanded[0],expanded[8])

    def test_proxy_expansion_rejects_duplicate_or_uncovered_members(self):
        result=dict(config=dict(series=2,parallel=2,parallel_representatives=1),zone_descriptors=[
            dict(physical_series_group_ids=[1,2],parallel_member_indices=[[0,0]])])
        with self.assertRaisesRegex(ValueError,"Duplicate parallel"):benchmark.expand_proxy(result,dict(cells=[{}]))
        result["zone_descriptors"][0]["parallel_member_indices"]=[[0,1]]
        result["zone_descriptors"][0]["physical_series_group_ids"]=[1]
        with self.assertRaisesRegex(ValueError,"does not cover"):benchmark.expand_proxy(result,dict(cells=[{}]))

    def test_two_bin_rng_only_changes_declared_draws_and_consumes_original(self):
        original=np.random.default_rng(2026)
        reference=np.random.default_rng(2026)
        proxy=benchmark._GeneratorProxy(original,[10.,19.],.145)
        values=proxy.uniform(-.045,.045,size=2)
        np.testing.assert_allclose(values,[-.045,.045],atol=1e-15)
        reference.uniform(-.045,.045,size=2)
        self.assertEqual(original.integers(100000),reference.integers(100000))
        with self.assertRaisesRegex(RuntimeError,"exhausted"):proxy.uniform(-.045,.045)

    def test_synthetic_hooks_do_not_patch_global_numpy_or_population_module(self):
        import echem.m50t_pack as core
        import echem.m50t_population as population_module
        original_numpy=core.np;original_population=core.measured_population
        self.addCleanup(setattr,core,"np",original_numpy)
        self.addCleanup(setattr,core,"measured_population",original_population)
        cohort=json.loads((ROOT/"datasets/m50t_parallel/source/cohort.json").read_text(encoding="utf-8"))
        original_cells=original_population(cohort,32,2026+8,25.)
        config=dict(modules=1,series=12,seed=2026,initial_soc_pct=14.5)
        metadata=benchmark.install_synthetic_challenge(config)
        self.assertIs(population_module.np,np)
        self.assertIsNot(core.np,np)
        self.assertEqual(metadata["weak_physical_series_ids"],[9])
        changed=core.measured_population(cohort,32,2026+8,25.)
        for a,b in zip(original_cells,changed,strict=True):
            self.assertAlmostEqual(a["capacity_scale"]*.8,b["capacity_scale"])
            self.assertEqual(a["extra_resistance_ohm"],b["extra_resistance_ohm"])
        schedule=[.145+core.np.random.default_rng(2026).uniform(-.045,.045)]
        self.assertAlmostEqual(schedule[0],.19)
        np.testing.assert_allclose(core.np.random.default_rng(2026).uniform(-.045,.045,size=12),
            np.array([.10 if i==8 else .19 for i in range(12)])-.145)


if __name__=="__main__":unittest.main()
