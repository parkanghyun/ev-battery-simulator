"""Build a factual role catalogue for acquired and literature-only M50T sources.

Acquisition, parameter calibration and independent validation are separate
statuses. This catalogue never turns a measured lookup into a DFN lifetime fit.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from echem.m50t_evidence import M50TEvidence, EvidenceError


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def asset(path):
    return {"path": path.relative_to(ROOT).as_posix(), "exists": path.is_file(),
            "sha256": sha(path) if path.is_file() else None}


def build():
    data = ROOT / "datasets"
    evidence = M50TEvidence()
    calendar_query = evidence.calendar_state(25, 50, 100)
    cycling_query = evidence.cycling_state("kirkaldy2024", "Expt2_2_C", efc=100)
    cohort_path = data / "m50t_parallel/source/cohort.json"
    cohort = read(cohort_path)
    cohort_manifest_path = data / "m50t_parallel/source/download_manifest.json"
    cohort_manifest = read(cohort_manifest_path)
    for item in cohort_manifest["files"]:
        p = cohort_path.parent / item["relative_path"]
        if not p.is_file() or sha(p) != item["sha256"]:
            raise EvidenceError("Parallel characterization source checksum mismatch")
    cycle_path = data / "m50t_cycling/cycling_loss_table.json"
    calendar_path = data / "m50t_calendar/calendar_loss_table.json"
    cycle = read(cycle_path)
    calendar = read(calendar_path)
    stanford = data / "m50t_cycling/stanford_holdout.json"
    stanford_receipt_path = data / "m50t_cycling/stanford_extraction_report.json"
    stanford_receipt = None
    if stanford.is_file() and stanford_receipt_path.is_file():
        stanford_receipt = read(stanford_receipt_path)
        if sha(stanford) != stanford_receipt.get("source_table_sha256"):
            raise EvidenceError("Stanford measured summary checksum mismatch")
        for item in stanford_receipt.get("source_artifacts", []):
            source_path = data / "m50t_cycling/source/stanford" / item["name"]
            if not source_path.is_file() or sha(source_path) != item["sha256"]:
                raise EvidenceError("Stanford metadata/source artifact checksum mismatch")
    entries = [
        {"id": "ai2022_composite_structure", "source_type": "primary_paper_and_shipped_parameter_prior",
         "urls": ["https://doi.org/10.1016/j.jpowsour.2022.231142"],
         "role": "Composite graphite/silicon negative-electrode DFN structure and parameter prior",
         "status": "active_literature_prior", "artifact": asset(ROOT / "echem/m50t_candidate.py"),
         "limits": ["Shipped Chen2020_composite reuses M50 and other electrode measurements",
                    "Not a uniquely identified M50T material-property or lifetime parameter set"]},
        {"id": "chen2020_oregan2022_prior", "source_type": "primary_parameterisation_papers",
         "urls": ["https://doi.org/10.1149/1945-7111/ab9050", "https://doi.org/10.1016/j.electacta.2022.140700"],
         "role": "M50-family electrochemical/thermal prior and comparison reference",
         "status": "literature_prior_not_exact_M50T_calibration",
         "limits": ["M50 is not automatically interchangeable with M50T or M50LT"]},
        {"id": "stanford_warwick_parallel2024", "source_type": "measured_cell_characterisation",
         "urls": ["https://data.mendeley.com/datasets/zh58byr53c/1", "https://doi.org/10.1016/j.dib.2024.110227"],
         "role": "Paired fresh-cell capacity/pulse-resistance cohort for numerical grouping populations",
         "status": "active_measured_cohort", "cell_count": len(cohort["cells"]),
         "artifact": asset(cohort_path), "raw_files_verified": len(cohort_manifest["files"]),
         "limits": ["Resampling19 cells to32 or3456 is a virtual population, not independently measured cells",
                    "10s DCIR includes polarization; not directly a DFN microscopic or instantaneous contact resistance",
                    "No measured distribution of aging rates or rare-cell faults"]},
        {"id": "kirkaldy2024_m50t_cycling", "source_type": "measured_condition_specific_cycling",
         "urls": ["https://zenodo.org/records/10637534", "https://doi.org/10.1016/j.jpowsour.2024.234185"],
         "role": "Bounded source/cell-specific capacity/resistance reference lookup; initialC/D data for a separate possible BOL fit/holdout",
         "status": "active_measured_reference_lookup", "curve_count": len(cycle["curves"]),
         "artifact": asset(cycle_path),
         "split_roles": {"Expt2_2_C": "candidate_BOL_calibration_source; acceptance requires separate fit report",
                         "Expt2_2_D": "candidate_post_freeze_cell_holdout; not previously unseen public data"},
         "limits": [cycle["efc_definition"], cycle["calendar_double_count_warning"],
                    "Measured lookup is not a mechanistic SEI/plating identification or real-EV RUL truth"]},
        {"id": "warwick_calendar2025", "source_type": "measured_calendar_condition_summary",
         "urls": ["https://zenodo.org/records/14577286", "https://doi.org/10.1016/j.apenergy.2024.125221"],
         "role": "Exact-temperature/exactSOC bounded calendar capacity reference lookup; DVA anodeLAM comparison",
         "status": "active_measured_reference_lookup", "condition_count": len(calendar["curves"]),
         "artifact": asset(calendar_path),
         "limits": ["117 cells/39conditions/three initial replicates; summaries only, not individual aging-rate distributions",
                    "Capacity normalized to first conditionmeanC/3RPT at25C; storageSOC reset afterRPT",
                    "PeriodicRPT exposure not removed; adding to cyclingtotal or nativeDFNSEI may double-count",
                    "ChangingT/SOC accumulation and extrapolation are not validated by this fixed-condition table"]},
        {"id": "stanford_udds2022", "source_type": "independent_real_driving_cell_aging_dataset",
         "urls": ["https://pmc.ncbi.nlm.nih.gov/articles/PMC8892076/", "https://osf.io/qsabn/"],
         "role": "External measured driving/charging degradation comparison",
         "status": "active_external_measured_holdout_reference_not_yet_DFN_scored" if stanford_receipt else "acquisition_or_access_pending_not_applied",
         "artifact": asset(stanford),
         "extraction_receipt": asset(stanford_receipt_path),
         "selected_cells": stanford_receipt.get("selected_cells") if stanford_receipt else None,
         "selected_capacity_diagnostics": stanford_receipt.get("selected_capacity_diagnostics") if stanford_receipt else None,
         "license_confirmed": stanford_receipt.get("license_confirmed") if stanford_receipt else None,
         "whole_MAT_checksum_verified": False,
         "limits": ["A source being listed does not mean it was used to fit or independently validate this DFN",
                    "Native throughput, cycle and capacity definitions must be preserved; no cross-source averaging",
                    "Selected partialMAT capacity columns/diagnostic metadata only; full-file hash andEFC not reconstructed"]},
        {"id": "aau_m50t_thermal2025", "source_type": "restricted_experimental_dataset",
         "urls": ["https://zenodo.org/records/17550182"],
         "role": "Potential cold/thermal HPPC-FUDS-HWFET validation target",
         "status": "restricted_access_not_downloaded_not_applied",
         "limits": ["No access request or permission bypass; no assertion that this restricted source calibrated the model"]},
        {"id": "li2025_degradation_mechanisms", "source_type": "primary_mechanism_model_comparison",
         "urls": ["https://pmc.ncbi.nlm.nih.gov/articles/PMC11926349/", "https://zenodo.org/records/14995785"],
         "role": "SEI/plating/cracking/LAM/dryout mechanism and implementation comparison",
         "status": "literature_reference_not_transplanted_coefficients",
         "limits": ["Custom model and initial-state definitions differ; matching units do not establish coefficient interchangeability",
                    "Published fits to reused cells are not new independent holdout evidence"]},
    ]
    return {"schema_version": 1, "scope": "M50T evidence roles and availability; no claim that every source is an active fitted model",
        "source_count": len(entries), "sources": entries,
        "current_model_acceptance": {"DFN_candidate": "M50T-targeted composite literature-prior candidate",
            "M50T_pack_or_lifetime_validation_complete": False,
            "BOL_calibration_acceptance": "Requires separate source-bound fit and post-freeze holdout report",
            "native_SEI_plating_coefficients_validated": False,
            "calendar_and_cycle_total_loss_addition_allowed": False},
        "lookup_checks": {"calendar": calendar_query, "cycling": cycling_query},
        "public_csv_contract": ["vehicle_id", "cycle_id", "timestamp_s", "voltage_v", "current_a", "temperature_c"],
        "add_bms_soh_estimator_or_training_truth_labels": False,
        "capacity_retention_role": "Internal physical-capacity/reference measurement ratio only; not BMSestimatedSOH or a new rawCSVcolumn",
        "notes": ["Reference projections do not automatically overwrite physical-cell state or generate real-world RUL truth",
                  "TheE78 vehicle calibration/oldstudy is a different cell baseline, not silently copied into M50T electrochemistry",
                  "Numeric benchmark and measured-validation evidence have different purposes"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "datasets/m50t_evidence_catalog.json")
    args = parser.parse_args()
    value = build()
    target = args.output.resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({"output": str(target), "sources": value["source_count"], "sha256": sha(target)}))


if __name__ == "__main__":
    main()
