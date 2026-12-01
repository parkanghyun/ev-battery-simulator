"""Few-second, one-cell DFN/ROM prototype probe; never a lifetime qualification."""
import argparse
import copy
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from echem.m50t_calibrated import build_calibrated_candidate
from echem.m50t_candidate import OPTIONS
from echem.m50t_rom import LocalDFNROM,ROMDomain,ROMDomainError
from echem.shared_engine import SharedDFNTemplate
from echem.m50t_execution import resolve_compile_policy,activate_compile_policy,verify_template_backend


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",type=Path)
    parser.add_argument("--order",type=int,default=16)
    parser.add_argument("--reference-mesh",action="store_true")
    parser.add_argument("--compile-online",choices=("vm","native","auto"),default="vm")
    parser.add_argument("--compile-source",choices=("vm","native","auto"),default="vm")
    parser.add_argument("--reanchor-horizon",type=float,help="Experimental fixed-q wrapper; force a short local horizon")
    args=parser.parse_args()
    parameters,identity=build_calibrated_candidate(ROOT/"calibration/m50t_initial_state.json")
    from echem.m50t_candidate import MESH
    mesh=MESH if args.reference_mesh else dict(x_n=4,x_s=4,x_p=4,r_n=6,r_n_prim=6,r_n_sec=6,r_p=6)
    setup=time.perf_counter()
    source_policy=resolve_compile_policy({"vm":False,"native":True,"auto":"auto"}[args.compile_source])
    activate_compile_policy(source_policy)
    template=SharedDFNTemplate(parameters,identity=identity,options=OPTIONS,mesh=mesh,
        empirical_aging=True,initial_soc=.6,initial_temperature_c=25.,
        solver_settings={"options":{"num_threads":1,"compile":source_policy["compile_solver"]}})
    source_backend=verify_template_backend(template,source_policy)
    teacher=template.create_cell();origin=teacher.runtime_snapshot()
    source_initial=copy.deepcopy(teacher.state)
    compile_online={"vm":False,"native":True,"auto":"auto"}[args.compile_online]
    factory=LocalDFNROM;domain=ROMDomain()
    if args.reanchor_horizon is not None:
        from echem.m50t_rom_reanchor import ReanchoredDFNROM
        factory=ReanchoredDFNROM
        domain=ROMDomain(max_horizon_s=args.reanchor_horizon)
    start=time.perf_counter();rom=factory.from_cell(teacher,order=args.order,compile_online=compile_online,domain=domain)
    rom_setup=time.perf_counter()-start;rom_origin=rom.runtime_snapshot()
    rom_initial=rom.state
    initial_correspondence={"current_equal":rom_initial["cell_current_a"]==source_initial["cell_current_a"],
        "voltage_error_v":rom_initial["voltage_v"]-source_initial["voltage_v"],
        "temperature_error_c":rom_initial["temperature_c"]-source_initial["temperature_c"],
        "source_cell_unchanged":teacher.state==source_initial}
    if not (initial_correspondence["current_equal"] and initial_correspondence["source_cell_unchanged"]
            and abs(initial_correspondence["voltage_error_v"])<1e-7):
        raise AssertionError("ROM must preserve the source cell's accepted initial state/current")
    rows=[];dfn_wall=rom_wall=0.
    currents=[.5,-1.5,2.,0.,-.75,1.25]
    for index,current in enumerate(currents):
        dt=.5
        start=time.perf_counter();reference=teacher.step(dt,current,25.);dfn_wall+=time.perf_counter()-start
        start=time.perf_counter();trial=rom.preview_step(dt,current,25.);reduced=rom.commit_preview(trial)
        rom_wall+=time.perf_counter()-start
        rows.append(dict(index=index+1,dt_s=dt,current_a=current,
            dfn_voltage_v=reference["voltage_v"],rom_voltage_v=reduced["voltage_v"],
            voltage_error_v=reduced["voltage_v"]-reference["voltage_v"],
            temperature_error_c=reduced["temperature_c"]-reference["temperature_c"],
            coulomb_SOC_error_fraction=reduced["reference_soc"]-reference["reference_soc"],
            reanchor_count=reduced.get("rom_reanchor_count",0),
            lithium_inventory_residual_mol=reduced["lithium_inventory_residual_mol"]))
    saved=rom.checkpoint();restart_state=rom.state
    rom.restore_runtime(rom_origin);rom.restore_checkpoint(saved)
    restart_equal=rom.state==restart_state
    before=rom.checkpoint();rejected=False
    try:rom.step(.5,4.,25.)
    except ROMDomainError:rejected=True
    receipt=dict(status="prototype_probe_only",source_mesh=mesh,domain=rom.identity["domain"],
        basis=rom.basis_diagnostics,operator=rom.operator_diagnostics,
        online_execution=rom.online_execution_policy,
        source_execution=source_backend,
        initial_state_correspondence=initial_correspondence,
        rom_build_seconds=rom_setup,source_and_rom_setup_seconds=time.perf_counter()-setup-dfn_wall-rom_wall,
        dfn_integration_seconds=dfn_wall,rom_online_seconds=rom_wall,
        online_speed_ratio=dfn_wall/rom_wall,heldout_currents_a=currents,
        max_voltage_error_v=max(abs(r["voltage_error_v"]) for r in rows),
        max_temperature_error_c=max(abs(r["temperature_error_c"]) for r in rows),
        max_coulomb_SOC_error_fraction=max(abs(r["coulomb_SOC_error_fraction"]) for r in rows),
        max_inventory_residual_mol=max(abs(r["lithium_inventory_residual_mol"]) for r in rows),
        checkpoint_exact_state_restart=restart_equal,OOD_current_rejected_atomic=rejected and rom.checkpoint()==before,
        reanchor_receipts=copy.deepcopy(getattr(rom,"_reanchors",[])),
        rows=rows,limitations=["Only3 seconds,1 cell,60%SOC25Cfresh; no100cycle or vehicle accuracy claim.",
            "Frozen state Jacobian; current nonlinearities use original DFN algebraic/RHS expressions.",
            "No automatic DFN fallback; the reconstructed state is an approximation.",
            "Build and online times are separate; no pack-scale speed extrapolation."])
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(receipt,ensure_ascii=False,indent=2))


if __name__=="__main__":main()
