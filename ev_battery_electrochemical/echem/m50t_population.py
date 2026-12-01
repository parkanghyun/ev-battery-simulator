"""Measured paired cohort and temperature-stratified representative groups.

The grouping functions are the source-identical, numerically screened reduction
algorithm. Repeated measured samples create virtual cells, not extra tests.
"""
import numpy as np
from scipy.cluster.hierarchy import cut_tree, linkage


def measured_population(source, count, seed, initial_temperature_c, temperature_spread_c=0.):
    cells=source["cells"]
    q=np.array([c["capacity_ah"] for c in cells],dtype=float)
    r=np.array([c["dcir_ohm"] for c in cells],dtype=float)
    if len(cells)<8 or not np.isfinite(q).all() or not np.isfinite(r).all() or min(q)<=0 or min(r)<=0:
        raise ValueError("Need a finite positive measured M50T capacity/DCIR cohort")
    order=np.random.default_rng(seed).permutation(len(cells))
    indexes=np.resize(order,count)
    factors=q[indexes]/np.mean(q[indexes])
    zones=np.resize(np.linspace(-temperature_spread_c,temperature_spread_c,5),count)
    return [dict(physical_cell_id=j+1,source_cell_id=str(cells[k]["cell_id"]),
                 capacity_scale=float(factors[j]),extra_resistance_ohm=float(r[k]-min(r)),
                 retention=1.,initial_temperature_c=float(initial_temperature_c+zones[j]),
                 boundary_c=float(initial_temperature_c+zones[j]))
            for j,k in enumerate(indexes)]


def group_population(cells, count, *, metadata=None):
    """Protect weak/cold/hot exemplars and, where feasible, exact thermal zones.

    Protected exemplars have multiplicity one. No post-run selection is used.
    Group means retain total nominal/retained capacity and mean contact R, not
    the unresolved within-group distribution or exact parallel conductance.
    For >=8 representatives, distinct initial/boundary temperature pairs cannot
    share a group when the representative budget permits that constraint.
    ``metadata`` optionally receives the actual grouping/fallback disclosure.
    """
    n = len(cells)
    thermal_key = lambda j: (float(cells[j]["initial_temperature_c"]),
                             float(cells[j]["boundary_c"]))

    def disclose(groups, strategy, fallback=False):
        mixed = sum(len({thermal_key(j) for j in members}) > 1 for members in groups)
        if metadata is not None:
            metadata.update(strategy=strategy, thermal_strata_preserved=mixed == 0,
                            mixed_thermal_groups=mixed, thermal_budget_fallback=fallback,
                            independent_groups=len(groups), represented_cells=n)
        return groups

    if count == n:
        return disclose([[j] for j in range(n)], "full_independent_cells")
    if not 2 <= count < n:
        raise ValueError("Use 2..31 representatives or full32")
    feature_names = ("capacity_scale", "extra_resistance_ohm", "retention",
                     "initial_temperature_c", "boundary_c")
    features = np.array([[c[k] for k in feature_names] for c in cells])
    qeffective = np.array([c["capacity_scale"]*c["retention"] for c in cells])
    protected = [int(np.argmin(qeffective))]
    if count >= 4:
        for index in (int(np.argmin(features[:, 3])), int(np.argmax(features[:, 3]))):
            if index not in protected:
                protected.append(index)
    remaining = [j for j in range(n) if j not in protected]
    scale = np.std(features, axis=0)
    scale[scale < 1e-12] = 1.0
    normalized = (features-np.mean(features, axis=0))/scale
    groups = [[j] for j in protected]
    fallback = False
    if count >= 8:
        zones = {}
        for j in remaining:
            zones.setdefault(thermal_key(j), []).append(j)
        if len(groups)+len(zones) <= count:
            groups.extend(zones[key] for key in sorted(zones))
            while len(groups) < count:
                splittable = [j for j, members in enumerate(groups) if len(members) > 1]
                # Capacity/R/retention are globally standardized once. Split
                # the most variable remaining stratum, using size/index only
                # as deterministic tie breakers when variance is equal.
                selected = max(splittable, key=lambda j: (
                    float(np.var(normalized[groups[j], :3], axis=0).sum()),
                    len(groups[j]), -j))
                members = groups[selected]
                labels = cut_tree(linkage(normalized[members, :3], method="ward"),
                                  n_clusters=[2]).ravel()
                split = [[members[k] for k in np.flatnonzero(labels == label)]
                         for label in sorted(set(labels))]
                if len(split) != 2 or not all(split):
                    raise ValueError("Thermal-stratum split did not produce two nonempty groups")
                groups[selected:selected+1] = split
            return disclose(groups, "protected_extremes_exact_thermal_strata_then_Q_R_retention_Ward")
        fallback = True
        import warnings
        warnings.warn(
            "Protected exemplars plus distinct thermal zones exceed the representative budget; "
            "falling back to Ward grouping that may mix thermal states.", RuntimeWarning,
            stacklevel=2)
    remaining_count = count-len(groups)
    if remaining_count == 1:
        groups.append(remaining)
    else:
        labels = cut_tree(linkage(normalized[remaining], method="ward"), n_clusters=[remaining_count]).ravel()
        groups.extend([[remaining[k] for k in np.flatnonzero(labels == label)]
                       for label in sorted(set(labels))])
    return disclose(groups, "protected_extremes_Ward_with_possible_thermal_mixing", fallback)


def representatives(cells, groups):
    result = []
    for members in groups:
        rep = {key: float(np.mean([cells[j][key] for j in members]))
               for key in ("capacity_scale", "extra_resistance_ohm",
                           "initial_temperature_c", "boundary_c")}
        # Preserve summed retained capacity when capacity and retention correlate.
        rep["retention"] = float(sum(cells[j]["capacity_scale"]*cells[j]["retention"]
                                     for j in members)/(len(members)*rep["capacity_scale"]))
        result.append(rep)
    return result
