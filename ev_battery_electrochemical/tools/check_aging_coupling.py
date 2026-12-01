"""Map accessible area to actual DFN 20 s DCIR, avoiding double counting."""
import json
import sys
from pathlib import Path
import numpy as np
from scipy.interpolate import PchipInterpolator

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from echem.e78_parameters import build_e78_candidate, apply_e78_dynamic_fit
from echem.engine import DFNCellEngine
from echem.checkpoint import canonical_json

MESH = {"x_n":10,"x_s":8,"x_p":10,"r_n":12,"r_p":12}


def main():
    parameters, identity, _ = apply_e78_dynamic_fit(*build_e78_candidate())
    def pulse(q, extra=0.):
        e = DFNCellEngine(parameters, identity=identity, initial_soc=.5, initial_temperature_c=20,
                          options={"SEI":"none","lithium plating":"none"}, empirical_aging=True,
                          initial_capacity_retention=q, initial_extra_resistance_ohm=extra, mesh=MESH)
        v = e.state["voltage_v"]
        result = e.step(20, -78, 20, capacity_retention=q, extra_resistance_ohm=extra)
        return (result["voltage_v"]-v)/78
    qs = [.5,.55,.6,.65,.7,.75,.8,.85,.9,.95,1.]
    rs = [pulse(q) for q in qs]
    curve = PchipInterpolator(qs, rs, extrapolate=False)
    cases = []
    for q, ratio in ((.5322,2.8114),(.54752,1.74642),(.9,1.3),(.8,1.5)):
        target = rs[-1] * ratio
        extra = max(0.,target-float(curve(q)))
        actual = pulse(q,extra)
        error = (actual-target)/target
        cases.append({"capacity_ratio":q,"target_resistance_ratio":ratio,
                      "extra_contact_ohm":extra,"actual_resistance_ohm":actual,
                      "target_resistance_ohm":target,"relative_error":error,
                      "passed_one_percent_mapping_check":abs(error)<.01})
    result = {"schema_version":1,"status":"numerical_DFN_mapping_not_independent_aging_validation",
              "parameter_sha256":identity["parameter_sha256"],"mesh":MESH,
              "protocol":{"temperature_c":20.,"initial_electrode_soc":.5,"cell_current_a":-78.,"duration_s":20.},
              "capacity_ratio_nodes":qs,"area_only_dcir_ohm":rs,"fresh_model_dcir_ohm":rs[-1],
              "contact_resistance_ohm":float(parameters["Contact resistance [Ohm]"]),
              "validation_cases":cases,"mapping_checks_passed":all(c["passed_one_percent_mapping_check"] for c in cases),
              "limitations":["Model response mapping only; measured E78 ratio is transferred onto the fresh DFN DCIR.",
                             "This does not independently identify LLI/LAM/contact effects or validate aged-cell voltage/temperature.",
                             "A target below the area-only DCIR cannot be represented with positive contact resistance; no negative resistance is invented.",
                             "SOC/temperature/duration outside the stated pulse protocol remain unvalidated."]}
    target = ROOT/"calibration/e78_aging_coupling.json"
    target.write_text(canonical_json(result)+"\n",encoding="utf-8")
    print(json.dumps({"artifact":str(target),"fresh_dcir_ohm":rs[-1],"mapping_checks_passed":result["mapping_checks_passed"],"cases":cases}))
    return 0 if result["mapping_checks_passed"] else 2

if __name__=="__main__": raise SystemExit(main())
