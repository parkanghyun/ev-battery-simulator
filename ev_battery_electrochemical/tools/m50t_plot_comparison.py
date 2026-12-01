"""Plot source-bound numerical reduction traces, not measured vehicle accuracy."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read(folder):
    with (folder/"trace.csv").open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    data = {key: np.array([float(row[key]) for row in rows]) for key in rows[0]}
    with np.load(folder/"physical_cell_traces.npz") as branch:
        data["branches"] = branch["current_a"].copy()
        data["cell_temperatures"] = branch["temperature_c"].copy()
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    args = parser.parse_args()
    study = args.study.resolve()
    assessment = json.loads((study/"assessment.json").read_text(encoding="utf-8"))
    cases = assessment["cases"]
    names = {"fresh_25C_drive":"Fresh, T = 25°C", "cold_5C_drive":"Fresh, T = 5°C",
             "hot_40C_frozen_aged":"Frozen aged state, T = 40°C", "low_soc_cutoff":"Low-SOC cutoff stress"}
    colors = {2:"#c56b11",4:"#7755aa",8:"#008b76"}
    fig, axes = plt.subplots(len(cases),3,figsize=(15,2.8*len(cases)),squeeze=False)
    for row, case in enumerate(cases):
        identity=case["id"]
        full=read(study/f"{identity}_32")
        for count,color in colors.items():
            reduced=read(study/f"{identity}_{count}")
            n=min(len(full["timestamp_s"]),len(reduced["timestamp_s"]))
            t=full["timestamp_s"][:n]
            axes[row,0].plot(t,1000*(reduced["voltage_v"][:n]-full["voltage_v"][:n]),color=color,label=f"{count} groups",marker="o" if n<3 else None)
            delta=np.max(np.abs(reduced["branches"][:n]-full["branches"][:n]),axis=1)
            axes[row,1].plot(t,delta,color=color,label=f"{count} groups",marker="o" if n<3 else None)
            temp_error=np.max(np.abs(reduced["cell_temperatures"][:n]-full["cell_temperatures"][:n]),axis=1)
            axes[row,2].plot(t,temp_error,color=color,marker="o" if n<3 else None)
        axes[row,0].set_title(names.get(identity,identity)+(" (one sample)" if len(full["timestamp_s"])==1 else ""))
        axes[row,0].set_ylabel("Terminal voltage difference (mV)")
        axes[row,1].set_ylabel("Worst cell current error (A)")
        axes[row,2].set_ylabel("Worst cell temperature error (°C)")
        axes[row,2].axhline(.5,color="#ad2737",ls="--",lw=1)
        axes[row,1].axhline(.25,color="#ad2737",ls="--",lw=1,label="Declared 0.25 A limit")
        for ax in axes[row]:
            ax.grid(alpha=.2)
            ax.set_xlabel("Simulated time (s)")
            ax.spines[["top","right"]].set_visible(False)
    axes[0,0].legend(fontsize=9,ncol=3)
    axes[0,1].legend(fontsize=8,ncol=2)
    declaration=json.loads((study/"declared_protocol.json").read_text(encoding="utf-8"))
    scope="Effective initial-state fit only; no vehicle/lifetime validation" if declaration.get("bol_calibration") else "Uncalibrated prior; no lifetime validation"
    fig.suptitle("1S32P composite DFN: reduction error versus 32 independent cells\nNumerical comparison only. "+scope,fontsize=13)
    fig.tight_layout(rect=(0,0,1,.95))
    fig.savefig(study/"grouping_comparison.png",dpi=160)
    plt.close(fig)
    report=study/"report.html"
    if report.exists():
        document=report.read_text(encoding="utf-8")
        picture='<p><img src="grouping_comparison.png" alt="전체32셀과군집비교" style="width:100%;height:auto"></p>'
        if "grouping_comparison.png" not in document:
            document=document.replace("<table>",picture+"<table>",1)
            report.write_text(document,encoding="utf-8")
    print(study/"grouping_comparison.png")


if __name__=="__main__":main()
