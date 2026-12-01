"""Rebuild local ROM charts at an accepted pack state, with durable anchors."""
from __future__ import annotations

import copy
from dataclasses import asdict
from pathlib import Path
import hashlib

import numpy as np
import pybamm

from .checkpoint import SCHEMA_VERSION, content_hash, seal_checkpoint, validate_checkpoint
from .engine import AMBIENT_INPUT, AREA_INPUT, CONTACT_INPUT, CURRENT_INPUT
from .m50t_rom import LocalDFNROM, ROMDomain, ROMDomainError
from .m50t_rom_batch import BatchedLocalDFNROM, COUNTER_NAMES, _array_digest


ANCHOR_ENGINE = "M50TReanchoredBatchAnchor"
IMPLEMENTATION_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _array(value, shape, name):
    values = np.asarray(value)
    if values.dtype.kind not in "fiu" or values.shape != shape or not np.isfinite(values).all():
        raise ValueError(f"Expected finite {name} with shape {shape}")
    return values.astype(float, copy=True)


def _rows(value, count, name):
    values = np.asarray(value)
    if values.ndim == 0:
        values = np.repeat(values[None], count)
    return _array(values, (count,), name)


def _factory_name(factory):
    return f"{factory.__module__}.{factory.__qualname__}"


def _source_layout(sources, count, names, nd, na):
    if len(sources) != count:
        raise ValueError("One source descriptor per accepted ROM row is required")
    for source in sources:
        model = source.simulation.built_model
        if tuple(source.template.input_names) != names or (model.len_rhs, model.len_alg) != (nd, na):
            raise ValueError("Source template layout differs from the accepted batch")


def _clone_source(source, y, inputs, counters, clock):
    clone = copy.copy(source)
    clone._inputs = inputs.copy()
    clone._counters = counters.copy()
    clone._fingerprint = copy.deepcopy(source._fingerprint)
    clone._fingerprint.update(
        state_storage="reconstructed_ROM_anchor_for_linearization",
        original_source_fingerprint_sha256=content_hash(source._fingerprint),
        reconstructed_anchor_sha256=content_hash(dict(
            full_y=y.tolist(), time_s=clock, inputs=inputs, counters=counters)),
    )
    # The local factory consumes full y, time, held inputs and counters. The
    # carrier has no time-integrated DFN trajectory or invented derivatives.
    clone._accepted_solution = pybamm.Solution(
        [np.array([clock])], [y[:, None].copy()], source.simulation.built_model,
        clone._inputs,
    )
    clone._cached_solution = clone._cached_inputs = clone._cached_observables = None
    return clone


def _validate_counters(counters):
    by_name = dict(zip(COUNTER_NAMES, counters.T, strict=True))
    count = by_name["accepted_steps"]
    net = by_name["net_discharge_ah"]
    charged = by_name["charge_ah"]
    discharged = by_name["discharge_ah"]
    throughput = by_name["throughput_ah"]
    tolerance = 1e-12 + 1e-10 * np.maximum(throughput, charged + discharged)
    if (np.any(count != np.floor(count)) or np.any(count < 0)
            or np.any(charged < 0) or np.any(discharged < 0) or np.any(throughput < 0)
            or np.any(np.abs(net - (discharged - charged)) > tolerance)
            or np.any(np.abs(throughput - (charged + discharged)) > tolerance)):
        raise ValueError("Saved anchor contains invalid Ah counters")


def _construct(payload, sources, local_factory, batch_factory):
    count, nd, na = payload["count"], payload["nd"], payload["na"]
    names = tuple(payload["input_names"])
    _source_layout(sources, count, names, nd, na)
    if [content_hash(source._fingerprint) for source in sources] != payload["source_row_fingerprints"]:
        raise ValueError("Source row identity or order differs from the saved anchor")
    if _factory_name(local_factory) != payload["local_factory"]:
        raise ValueError("Local ROM factory differs from the saved anchor")
    y = _array(payload["full_y"], (count, nd + na), "anchor state")
    inputs = _array(payload["inputs"], (count, len(names)), "anchor inputs")
    counters = _array(payload["counters"], (count, len(COUNTER_NAMES)), "anchor counters")
    clocks = _array(payload["times"], (count,), "anchor clocks")
    currents = _array(payload["linearization_current_a"], (count,), "linearization currents")
    _validate_counters(counters)
    revision = payload["accepted_revision"]
    if type(revision) is not int or revision < 0 or np.any(clocks < 0):
        raise ValueError("Invalid accepted anchor clock or revision")
    domains = [ROMDomain(**domain) for domain in payload["domains"]]
    if len(domains) != count:
        raise ValueError("Each anchor row requires its own ROM domain")
    models = []
    for row, source in enumerate(sources):
        row_inputs = dict(zip(names, inputs[row].tolist(), strict=True))
        retention = row_inputs[AREA_INPUT] / source.base_interfaces
        if (not .1 - 1e-12 <= retention <= 1.05 + 1e-12
                or row_inputs[CONTACT_INPUT] < source.base_contact_ohm
                or row_inputs[AMBIENT_INPUT] <= 0
                or not domains[row].current_min_a <= row_inputs[CURRENT_INPUT] <= domains[row].current_max_a):
            raise ValueError("Saved anchor inputs violate the declared source and local bounds")
        row_counters = dict(zip(COUNTER_NAMES, counters[row].tolist(), strict=True))
        row_counters["accepted_steps"] = int(row_counters["accepted_steps"])
        carrier = _clone_source(source, y[row], row_inputs, row_counters, float(clocks[row]))
        local = local_factory.from_cell(
            carrier, order=payload["order"], domain=domains[row],
            forcing_currents_a=tuple(payload["forcing_currents_a"]),
            anchor_current_a=float(currents[row]), compile_online=payload["compile_online"],
        )
        if not np.array_equal(local._anchor_x, y[row, :nd]):
            raise ROMDomainError("Local factory changed accepted concentrations or thermal state")
        models.append(local)
    batch = batch_factory(models)
    batch._revision = revision
    if (not np.array_equal(batch._anchor_x, y[:, :nd]) or not np.array_equal(batch._u, inputs)
            or not np.array_equal(batch._counters, counters) or not np.array_equal(batch._times, clocks)):
        raise ROMDomainError("Rebuilt batch changed the accepted anchor state or counters")
    return batch


def build_reanchored_batch(batch, source_cells, *, capacity_retention, extra_resistance_ohm,
                           boundary_temperatures_c=None, local_factory=LocalDFNROM, batch_factory=None,
                           domain=None, order=None, anchor_current_a=None,
                           forcing_currents_a=(-3., -1., 0., 1., 3.), compile_online=False):
    """Return a candidate batch, continuity receipt and sealed anchor payload.

    Retention scales each row's original effective interface count. The extra
    resistance is the full contact increment over that source row's base value.
    Existing current, concentrations, cell temperature, clock and Ah stay fixed.
    A caller may accept the new chart alongside its next accepted pack interval.
    """
    sources = list(source_cells)
    count, nd, na = batch.count, batch._nd, batch._na
    names = tuple(batch._input_names)
    _source_layout(sources, count, names, nd, na)
    for name in ("nominal_capacity_ah", "base_interfaces", "base_contact_ohm", "initial_soc"):
        if not np.array_equal(getattr(batch, name), [getattr(source, name) for source in sources]):
            raise ValueError(f"Source rows differ in accepted {name}")
    if order is not None and order != batch.order:
        raise ValueError("Reanchoring must retain the current ROM order")
    retention = _rows(capacity_retention, count, "capacity retention")
    extra_r = _rows(extra_resistance_ohm, count, "extra contact resistance")
    if np.any((retention < .1) | (retention > 1.05)) or np.any(extra_r < 0):
        raise ValueError("Requested q/R is outside source material bounds")
    snapshot = batch.runtime_snapshot()
    accepted_digest = _array_digest(snapshot)
    old_inputs = snapshot["inputs"]
    inputs = old_inputs.copy()
    inputs[:, names.index(AREA_INPUT)] = batch.base_interfaces * retention
    inputs[:, names.index(CONTACT_INPUT)] = batch.base_contact_ohm + extra_r
    if boundary_temperatures_c is not None:
        boundaries = _rows(boundary_temperatures_c, count, "boundary temperatures")
        if np.any(boundaries <= -273.15):
            raise ValueError("Boundary temperatures must exceed absolute zero")
        inputs[:, names.index(AMBIENT_INPUT)] = boundaries + 273.15
    current = old_inputs[:, names.index(CURRENT_INPUT)]
    linear_current = current if anchor_current_a is None else _rows(anchor_current_a, count, "linearization current")
    domain_keys = tuple(asdict(ROMDomain()))
    if domain is None:
        domains = [ROMDomain(**{key: float(getattr(batch, "_domain_" + key)[row]) for key in domain_keys})
                   for row in range(count)]
    elif isinstance(domain, ROMDomain):
        domains = [domain] * count
    else:
        raise TypeError("Reanchor domain must be a ROMDomain")
    forcing = np.asarray(tuple(forcing_currents_a))
    if forcing.ndim != 1 or not forcing.size:
        raise ValueError("At least one finite forcing current is required")
    forcing = _array(forcing, forcing.shape, "forcing currents")
    for row, bounds in enumerate(domains):
        requested = np.r_[current[row], linear_current[row], forcing]
        if np.any((requested < bounds.current_min_a) | (requested > bounds.current_max_a)):
            raise ROMDomainError("Accepted, linearization or forcing current leaves the requested domain")
    before = batch.state
    old_y = _array(batch.reconstruct_full_states(), (count, nd + na), "accepted full state")
    # Solve only the algebraic potentials with the new held inputs. Copy every
    # differential state directly from the accepted reconstruction.
    z = old_y[:, nd:].copy()
    if not np.array_equal(inputs, old_inputs):
        z = batch._consistent(old_y[:, :nd], inputs, z)
    z = _array(z, (count, na), "reanchored algebraic potentials")
    full_y = np.concatenate((old_y[:, :nd], z), axis=1)
    old_inventory = _array(batch._mapped("_inventory", old_y, old_inputs), (count, 4), "old inventory")
    new_definition_inventory = _array(batch._mapped("_inventory", full_y, inputs), (count, 4), "new inventory")
    expected_observations = _array(batch._mapped("_observer", full_y, inputs), (count, 10), "expected observations")
    backend = getattr(batch, "array_backend", None)
    if batch_factory is None:
        batch_factory = type(batch) if backend is None else lambda rows: type(batch)(rows, backend)
    payload = dict(schema_version=SCHEMA_VERSION, engine=ANCHOR_ENGINE,
        implementation_sha256=IMPLEMENTATION_SHA256, local_factory=_factory_name(local_factory),
        count=count, nd=nd, na=na, input_names=list(names), order=batch.order,
        source_row_fingerprints=[content_hash(source._fingerprint) for source in sources],
        full_y=full_y.tolist(), inputs=inputs.tolist(), counters=snapshot["counters"].tolist(),
        times=snapshot["times"].tolist(), accepted_revision=snapshot["revision"],
        domains=[asdict(bounds) for bounds in domains], linearization_current_a=linear_current.tolist(),
        forcing_currents_a=forcing.tolist(), compile_online=compile_online)
    new = _construct(payload, sources, local_factory, batch_factory)
    if (new.identity["source_graph_sha256"] != batch.identity["source_graph_sha256"]
            or getattr(new, "array_backend", None) is not backend):
        raise ROMDomainError("Reanchor changed source functions or the compiled backend instance")
    after = new.state
    after_y = new.reconstruct_full_states()
    after_inventory = new._mapped("_inventory", after_y, new._u)
    inventory_residual = after_inventory - new_definition_inventory
    voltage_error = after["voltage_v"] - expected_observations[:, 0]
    temperature_change = after["temperature_c"] - before["temperature_c"]
    if (not np.array_equal(after_y[:, :nd], old_y[:, :nd])
            or not np.array_equal(after["reference_soc"], before["reference_soc"])
            or np.any(np.abs(voltage_error) > 1e-7) or np.any(np.abs(temperature_change) > 1e-10)
            or not np.isfinite(inventory_residual).all()
            or np.any(np.abs(inventory_residual) > np.maximum(1e-12, np.abs(new_definition_inventory) * 1e-10))):
        raise ROMDomainError("Reanchor failed concentration, thermal, SOC, voltage or inventory continuity")
    if _array_digest(batch.runtime_snapshot()) != accepted_digest:
        raise RuntimeError("Reanchor changed the original accepted batch")
    payload["batch_fingerprint_sha256"] = new._fingerprint
    receipt = dict(time_s=snapshot["times"].tolist(), row_count=count,
        accepted_state_unchanged=True, differential_state_max_abs_change=0.,
        temperature_max_abs_change_c=float(np.max(np.abs(temperature_change))),
        voltage_model_max_abs_error_v=float(np.max(np.abs(voltage_error))),
        voltage_change_under_requested_inputs_v=(after["voltage_v"] - before["voltage_v"]).tolist(),
        original_inventory_mol=old_inventory.tolist(),
        same_concentrations_under_new_inventory_definition_mol=new_definition_inventory.tolist(),
        input_definition_inventory_change_mol=(new_definition_inventory - old_inventory).tolist(),
        reconstruction_inventory_residual_mol=inventory_residual.tolist(),
        inventory_columns=["total", "negative", "positive", "electrolyte"],
        previous_batch_fingerprint_sha256=batch._fingerprint,
        new_batch_fingerprint_sha256=new._fingerprint, compiled_backend_reused=backend is not None)
    return new, receipt, seal_checkpoint(payload)


def restore_reanchored_batch(anchor_payload, source_cells, *, local_factory=LocalDFNROM,
                             batch_factory=BatchedLocalDFNROM):
    """Rebuild the saved chart and verify its exact operator fingerprint."""
    payload = validate_checkpoint(anchor_payload)
    if payload.get("engine") != ANCHOR_ENGINE or payload.get("implementation_sha256") != IMPLEMENTATION_SHA256:
        raise ValueError("Saved anchor requires the same batch reanchor implementation")
    batch = _construct(payload, list(source_cells), local_factory, batch_factory)
    if batch._fingerprint != payload["batch_fingerprint_sha256"]:
        raise ValueError("Rebuilt ROM operators differ from the durable anchor fingerprint")
    return batch
