"""Explicit initial-state series archetypes, without uniform four-series averaging.

Each 12S module keeps one initially low available-charge group and one initially
high contact-resistance-spread group as independent singleton histories. A real
medoid of the other ten groups represents those ten. These initial guards do not
detect unknown later defects or retain ten independent ageing/thermal histories.
The parallel grouping algorithm is applied unchanged to each selected real group.
"""
from __future__ import annotations

import numpy as np


def guarded_module3(populations, initial_socs, modules):
    """Return deterministic source-group/physical-ID mappings and disclosures.

``populations[j]`` and ``initial_socs[j]`` must be the original physical series
group j's cohort and SOC, generated before selection with the baseline seeds and
SOC RNG sequence. Public series IDs are one-based; source indices are zero-based.
No simulated endpoint or future degradation result participates in selection.
    """
    if type(modules) is not int or modules < 1 or len(populations) != modules*12:
        raise ValueError("guarded_module3 requires exactly12 physical series groups per module")
    socs = np.asarray(initial_socs, dtype=float)
    if socs.shape != (len(populations),) or not np.isfinite(socs).all() or np.any((socs <= 0)|(socs >= 1)):
        raise ValueError("Series-group initial SOC must be finite and strictly between0and1")
    features=[]
    for cells,soc in zip(populations,socs):
        if not cells:
            raise ValueError("A series archetype needs a nonempty original parallel population")
        q=np.asarray([c["capacity_scale"]*c["retention"] for c in cells],float)
        r=np.asarray([c["extra_resistance_ohm"] for c in cells],float)
        t=np.asarray([c["initial_temperature_c"] for c in cells],float)
        if (not all(np.isfinite(v).all() for v in (q,r,t)) or np.any(q<=0) or np.any(r<0)):
            raise ValueError("Invalid original series population capacity/contact resistance/temperature")
        features.append([float(soc),float(min(q)),float(np.std(q)),
                         float(max(r)),float(np.mean(r)),float(np.std(r)),
                         float(min(t)),float(max(t)),float(np.mean(t))])
    feature_array=np.asarray(features,float)
    plans=[];receipts=[]
    for module in range(modules):
        indices=list(range(module*12,(module+1)*12))
        # Available-charge proxy, not an identified discharge capacity or RPT.
        weak=min(indices,key=lambda j:(feature_array[j,0]*feature_array[j,1],j))
        other=[j for j in indices if j!=weak]
        high_r=max(other,key=lambda j:(feature_array[j,3],feature_array[j,4],-j))
        normal=[j for j in other if j!=high_r]
        matrix=feature_array[normal]
        scale=np.std(matrix,axis=0);scale[scale<1e-12]=1.
        standardized=(matrix-np.mean(matrix,axis=0))/scale
        # Squared-distance medoid is a real original group nearest the centroid.
        distances=np.sum((standardized[:,None,:]-standardized[None,:,:])**2,axis=2).sum(axis=1)
        medoid=normal[int(np.argmin(distances))]
        for source,represented,role in ((weak,[weak],"initial_low_available_charge_guard"),
                                         (high_r,[high_r],"initial_high_contact_spread_guard"),
                                         (medoid,normal,"normal_real_group_medoid")):
            plans.append({"module_id":module+1,"source_index":source,
                          "source_physical_series_group_id":source+1,
                          "physical_series_group_ids":[j+1 for j in represented],
                          "series_multiplicity":len(represented),"role":role})
        receipts.append({"module_id":module+1,"initial_weak_group_id":weak+1,
            "initial_high_contact_spread_group_id":high_r+1,"normal_medoid_group_id":medoid+1,
            "weak_available_charge_proxy":float(feature_array[weak,0]*feature_array[weak,1]),
            "high_contact_spread_ohm":float(feature_array[high_r,3]),
            "normal_physical_series_group_ids":[j+1 for j in normal]})
    flattened=[group for plan in plans for group in plan["physical_series_group_ids"]]
    if sorted(flattened)!=list(range(1,len(populations)+1)) or len(set(flattened))!=len(flattened):
        raise ValueError("Series archetype mapping must cover every physical series group exactly once")
    return plans,{"profile":"guarded_module3","selection_time":"initial_state_only",
        "weak_guard_metric":"minimum original branch capacity_scale*retention*initial_SOC_fraction",
        "resistance_guard_metric":"maximum original branch extra contact resistance; mean contact R tie-break",
        "normal_selection":"real original group squared-standardized-distance medoid; no state averaging",
        "source_population_basis":"all original physical groups generated with baseline seed+physical index and SOC RNG sequence",
        "series_weights_per_module":[1,1,10],"modules":receipts,
        "limitation":"initial selected group guards only; unknown/unresolved normal-group faults, thermal extrema and independent ageing may be omitted"}
