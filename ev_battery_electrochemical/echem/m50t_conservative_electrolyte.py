"""Research DFN with blocking current-collector faces in electrolyte transport."""
from __future__ import annotations

import copy
import hashlib
import inspect
from pathlib import Path
import threading

import numpy as np
import pybamm

from .checkpoint import content_hash, finite_json
from .engine import CURRENT_INPUT
from .shared_engine import SharedDFNTemplate


PROFILE = "m50t_electrolyte_zero_collector_face_flux_v1"
PYBAMM_VERSION = "26.10.1.1"
ELECTROLYTE_FLUX = "Electrolyte flux [mol.m-2.s-1]"
ORIGINAL_FLUX = "Electrolyte flux before collector face correction [mol.m-2.s-1]"
ELECTROLYTE_DOMAINS = ["negative electrode", "separator", "positive electrode"]


def conservative_electrolyte_identity():
    """Fingerprint the independent research graph and upstream discretization."""
    if pybamm.__version__ != PYBAMM_VERSION:
        raise ValueError(f"{PROFILE} requires PyBaMM {PYBAMM_VERSION}")
    upstream = {
        "finite_volume": pybamm.FiniteVolume,
        "electrolyte_diffusion": pybamm.electrolyte_diffusion.Full,
        "surface_form_conductivity": (
            pybamm.electrolyte_conductivity.surface_potential_form.FullAlgebraic
        ),
    }
    return {
        "profile": PROFILE,
        "pybamm_version": PYBAMM_VERSION,
        "implementation_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "upstream_sha256": {
            name: hashlib.sha256(Path(inspect.getfile(cls)).read_bytes()).hexdigest()
            for name, cls in upstream.items()
        },
    }


class _CollectorBlockingMask(pybamm.SpatialVariableEdge):
    """Symbol evaluated as one on internal faces and zero at both collectors."""


class _CollectorBlockingFiniteVolume(pybamm.FiniteVolume):
    def spatial_variable(self, symbol):
        if not isinstance(symbol, _CollectorBlockingMask):
            return super().spatial_variable(symbol)
        mesh = self.mesh[symbol.domain]
        if (symbol.domain != ELECTROLYTE_DOMAINS or mesh.coord_sys != "cartesian"
                or self._get_auxiliary_domain_repeats(symbol.domains) != 1):
            raise ValueError("Collector blocking mask requires a 1D full-cell electrolyte mesh")
        face_weights = np.ones(mesh.npts + 1)
        face_weights[[0, -1]] = 0.0
        return pybamm.Vector(face_weights, domains=symbol.domains)


class _CollectorBlockingDiffusion(pybamm.electrolyte_diffusion.Full):
    def get_coupled_variables(self, variables):
        variables = super().get_coupled_variables(variables)
        raw_flux = variables[ELECTROLYTE_FLUX]
        if raw_flux.domain != ELECTROLYTE_DOMAINS or not raw_flux.evaluates_on_edges("primary"):
            raise ValueError("Expected edge-centred full-cell electrolyte flux")
        mask = _CollectorBlockingMask(
            "M50T blocking collector face mask", domains=raw_flux.domains, coord_sys="cartesian"
        )
        variables[ORIGINAL_FLUX] = raw_flux
        # FV divergence uses the exact same internal faces. Blocking collectors
        # replaces only the extrapolated migration flux at the two end faces.
        variables[ELECTROLYTE_FLUX] = mask * raw_flux
        return variables


class ConservativeM50TDFN(pybamm.lithium_ion.DFN):
    """Composite algebraic surface-form DFN with local no-flux enforcement."""

    def set_electrolyte_concentration_submodel(self):
        if pybamm.__version__ != PYBAMM_VERSION:
            raise ValueError(f"{PROFILE} requires PyBaMM {PYBAMM_VERSION}")
        if (self.options.whole_cell_domains != ELECTROLYTE_DOMAINS
                or self.options["particle phases"] != ("2", "1")
                or self.options["surface form"] != "algebraic"
                or self.options["dimensionality"] != 0
                or self.options["convection"] != "none"
                or self.options["SEI"] != "none"
                or self.options["lithium plating"] != "none"):
            raise ValueError("Collector flux correction requires the M50T composite research DFN options")
        self.submodels["electrolyte diffusion"] = _CollectorBlockingDiffusion(self.param, self.options)

    @property
    def default_spatial_methods(self):
        methods = super().default_spatial_methods
        methods["macroscale"] = _CollectorBlockingFiniteVolume()
        return methods


def conservative_template_from(source_template):
    """Build an independent research template using an unmodified DFN template's parameters."""
    if not isinstance(source_template, SharedDFNTemplate):
        raise TypeError("Expected a SharedDFNTemplate")
    source = source_template.prototype
    if ("conservative_electrolyte" in source._fingerprint
            or not source.empirical_aging or source._inputs[CURRENT_INPUT] != 0.0
            or float(source._accepted_solution.t[-1]) != 0.0):
        raise ValueError("Expected an original zero-time shared DFN prototype")

    template = copy.copy(source_template)
    template.lock = threading.RLock()
    template.cells_created = 0
    template.parameter_values = source_template.parameter_values.copy()
    template.base_identity = copy.deepcopy(source_template.base_identity)

    prototype = copy.copy(source)
    prototype.parameter_values = source.parameter_values.copy()
    prototype.identity = copy.deepcopy(source.identity)
    prototype.options = copy.deepcopy(source.options)
    prototype.mesh = copy.deepcopy(source.mesh)
    prototype.solver_settings = copy.deepcopy(source.solver_settings)
    prototype._inputs = source._inputs.copy()
    prototype._counters = source._counters.copy()
    prototype._fingerprint = copy.deepcopy(source._fingerprint)
    prototype._fingerprint["conservative_electrolyte"] = conservative_electrolyte_identity()
    finite_json(prototype._fingerprint)

    model = ConservativeM50TDFN(options=prototype.options)
    solver = pybamm.IDAKLUSolver(**prototype.solver_settings, on_failure="error")
    var_pts = {getattr(pybamm.standard_spatial_vars, name): count
               for name, count in prototype.mesh.items()}
    prototype.simulation = pybamm.Simulation(
        model, parameter_values=prototype.parameter_values, solver=solver, var_pts=var_pts
    )
    prototype._accepted_solution = prototype._initialize_at_zero()
    prototype._assert_solution(prototype._accepted_solution)
    template.prototype = prototype
    template.graph_signature = content_hash(prototype._fingerprint)
    template._compile_observer()
    return template
