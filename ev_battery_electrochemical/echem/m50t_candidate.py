"""Explicitly uncalibrated M50T-targeted composite DFN for reduction studies.

Ai2022 studies M50T; the shipped Chen2020_composite set reuses M50 and other
electrode measurements. This is a candidate, NOT an identified M50T lifetime
model. No E78 geometry, SOC mapping, ageing or cooling fit is inherited.
"""
from __future__ import annotations

import pybamm

from .parameters import bind_identity

OPTIONS = {"particle phases": ("2", "1"),
           "open-circuit potential": (("single", "current sigmoid"), "single"),
           "SEI": "none", "lithium plating": "none", "thermal": "lumped"}
MESH = {"x_n": 10, "x_s": 8, "x_p": 10, "r_n": 12,
        "r_n_prim": 12, "r_n_sec": 12, "r_p": 12}


def build_candidate():
    parameters = pybamm.ParameterValues("Chen2020_composite")
    # The distributed composite set omits the bulk negative-electrode density
    # required by lumped thermal DFN. This explicit solid-fraction-weighted
    # closure is an assumption, not a fitted M50T thermal property.
    primary = parameters["Primary: Negative electrode active material volume fraction"]
    secondary = parameters["Secondary: Negative electrode active material volume fraction"]
    density = (primary * parameters["Primary: Negative electrode density [kg.m-3]"]
               + secondary * parameters["Secondary: Negative electrode density [kg.m-3]"]) / (primary + secondary)
    parameters.update({"Negative electrode density [kg.m-3]": density}, check_already_exists=False)
    identity = {"cell_name": "M50T_target_composite_reduction_candidate",
                "calibration_status": "not_calibrated_to_M50T_pack_or_lifetime",
                "provenance": {
                    "parameter_set": "PyBaMM Chen2020_composite",
                    "pybamm_version": pybamm.__version__,
                    "composite_model": "https://doi.org/10.1016/j.jpowsour.2022.231142",
                    "M50_prior": "https://doi.org/10.1149/1945-7111/ab9050",
                    "role": "matched full-versus-grouped numerical comparison only",
                    "bulk_negative_density": "solid-fraction weighted primary/secondary closure; unvalidated thermal prior",
                    "native_SEI_and_plating": "disabled; example coefficients are not validated ageing",
                    "aged_state": "explicit synthetic accessible-area/contact-R sensitivity, not cycle ageing"}}
    return parameters, bind_identity(parameters, identity)
