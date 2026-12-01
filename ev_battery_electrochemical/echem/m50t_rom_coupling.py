"""ROM guesses with original, fully integrated DFN circuit acceptance.

This adapter never replaces a physical DFN state with a ROM state. A cheap
bounded voltage predictor may suggest branch currents. Every accepted interval
is still independently integrated by the original cell engines, checked against
the unchanged weighted KCL/common-voltage tolerances, and atomically committed.
An unhelpful predictor or rejected predicted seed falls back to the original
solver from the same accepted source state. Prediction is an execution cache,
not a checkpoint owner, degradation law or a new source of observations.
"""
from __future__ import annotations

import copy
import time

import numpy as np

from .engine import StepRejectedError
from .weighted_parallel import WeightedParallelPack,_finite


class ROMAssistedParallelPack(WeightedParallelPack):
    def __init__(self,engines,weights=None,*,predictor_options=None,predictor=None,
                 prediction_policy="near_zero_expensive",**kwargs):
        super().__init__(engines,weights,**kwargs)
        if prediction_policy not in ("near_zero_expensive","always","equal_current_transition"):
            raise ValueError("Unknown ROM predictor scheduling policy")
        self.prediction_policy=prediction_policy
        # A circuit group normally has8representatives. Build that one small
        # chart block together, still subject to the predictor's wall budget;
        # never build an entire216-state pack in a single prediction call.
        self._predictor_options=({"max_chart_builds_per_call":min(8,len(self.engines))}
                                 if predictor_options is None else predictor_options)
        self._rom_current_predictor=predictor

    def _predictor(self):
        if self._rom_current_predictor is None:
            from .m50t_rom_predictor import ROMCurrentPredictor
            self._rom_current_predictor=ROMCurrentPredictor(
                self.engines,self.weights,current_bound=self.current_bound,
                voltage_tolerance_v=self.voltage_tolerance_v,
                current_tolerance_a=self.current_tolerance_a,
                options=self._predictor_options)
        return self._rom_current_predictor

    def step_current(self,dt,current_a,ambient_c=25.,*,capacity_retention=None,
                     extra_resistance_ohm=None,boundary_temperatures_c=None,
                     initial_currents_a=None):
        # Input validation also occurs in the unchanged full DFN solver. The
        # predictor itself is required to reject malformed data before work.
        began=time.perf_counter();saved=self.runtime_snapshot()
        prediction={"status":"explicit_seed","currents_a":initial_currents_a}
        if initial_currents_a is None:
            target=_finite(current_a,"pack current")
            near_zero=abs(target/self.physical_cell_count)<=.05
            transition=abs(target-self.current_a)>.01*self.physical_cell_count
            expensive=self.last_diagnostics.get("preview_integrations",0)>=5*len(self.engines)
            eligible=self.prediction_policy=="always" or (near_zero and (transition or expensive))
            if eligible and self.prediction_policy=="equal_current_transition":
                # Initial guesses with opposite current signs can straddle the
                # steep original SiOx current sigmoid after a large transition.
                # This changes only that initial guess. The full DFN equations
                # still solve any physically required circulating currents.
                prediction=dict(currents_a=np.full(len(self.engines),target/self.physical_cell_count),
                    status="equal_per_cell_current_seed_only; full_DFN_circulation_still_solved")
            elif eligible:
                try:
                    prediction=self._predictor().predict(dt,current_a,ambient_c,
                        capacity_retention=capacity_retention,extra_resistance_ohm=extra_resistance_ohm,
                        boundary_temperatures_c=boundary_temperatures_c,
                        initial_currents_a=self._last_currents.copy())
                except BaseException:
                    self.restore_runtime(saved)
                    raise
            else:
                prediction={"status":"skipped_cheap_DFN_interval","currents_a":None}
        if not isinstance(prediction,dict):
            raise TypeError("ROM current predictor must return a result dictionary")
        seed=prediction.get("currents_a")
        diagnostics=copy.deepcopy(prediction.get("diagnostics",{}))
        diagnostics.update({key:copy.deepcopy(value) for key,value in prediction.items()
                            if key not in ("currents_a","diagnostics")})
        diagnostic_time=time.perf_counter()-began
        arguments=dict(capacity_retention=capacity_retention,extra_resistance_ohm=extra_resistance_ohm,
                       boundary_temperatures_c=boundary_temperatures_c)
        retried=False;failed_seconds=0.;failed_preview_integrations=0
        try:
            result=super().step_current(dt,current_a,ambient_c,**arguments,initial_currents_a=seed)
        except StepRejectedError as error:
            if seed is None:raise
            failed_preview_integrations=getattr(self,"_last_rejected_trial_info",{}).get("preview_integrations",0)
            # The first attempt already rolled back the DFN engines. Restore
            # again from the adapter boundary before the original initial guess.
            self.restore_runtime(saved);retried=True
            failed_seconds=time.perf_counter()-began-diagnostic_time
            diagnostics["full_DFN_seed_rejection"]=str(error)
            result=super().step_current(dt,current_a,ambient_c,**arguments)
        result.update(full_dfn_corrector=True,predictor_seed_used=seed is not None,
                      predictor_retry_baseline=retried,rom_predictor=diagnostics,
                      predictor_seconds=diagnostic_time,
                      failed_seed_corrector_seconds=failed_seconds,
                      failed_seed_preview_integrations=failed_preview_integrations,
                      all_full_DFN_preview_integrations=result["preview_integrations"]+failed_preview_integrations,
                      full_step_wall_seconds=time.perf_counter()-began)
        self.last_diagnostics.update({key:copy.deepcopy(result[key]) for key in
            ("full_dfn_corrector","predictor_seed_used","predictor_retry_baseline","rom_predictor",
             "predictor_seconds","failed_seed_corrector_seconds","failed_seed_preview_integrations",
             "all_full_DFN_preview_integrations","full_step_wall_seconds")})
        return result
