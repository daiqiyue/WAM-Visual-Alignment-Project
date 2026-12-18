"""Plot the full fixed-deadline result after an authoritative report exists."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent


def main():
    report = json.loads((HERE/"verified.json").read_bytes())
    assert report["verified_all"]
    primary = report["assessments"]["primary"]
    outcomes = ("success","target_terminal","stable_detached")
    methods = ("original","clean_goal","live_goal")
    labels = ("Original tape","Clean plate prior","Live plate position")
    metrics = ("Whole task","Mug on plate\nat endpoint","Detached placement\n+17 to +24")
    colors = ("#848e9a","#317082","#a74d2b")
    fig,(totals,paired) = plt.subplots(1,2,figsize=(11,4.1),layout="constrained",
                                      gridspec_kw={"width_ratios":[1.15,1]})
    columns = np.arange(len(outcomes))
    for i,(method,label,color) in enumerate(zip(methods,labels,colors)):
        center = columns+(i-1)*.24
        vals = [primary["columns"][method][m] for m in outcomes]
        counts = [r["true"] for r in vals]
        totals.bar(center,counts,width=.23,color=color,label=label)
        for x,count in zip(center,counts):
            totals.text(x,count+.65,str(count),ha="center",fontsize=9,color=color,fontweight="bold")
    totals.set(xticks=columns,
               xticklabels=[*metrics[:2],metrics[2]+"\n42 observed"],ylabel="Successful cases",
               ylim=(0,primary["cases"]+4),title="48 exposed primary OOD cases")
    totals.legend(frameon=False,loc="upper right",fontsize=9)
    totals.set_axisbelow(True)
    totals.yaxis.grid(alpha=.16)
    differences = report["paired_intervals"]["metrics"]
    comparators = ("original","clean_goal")
    offsets = [-.12,.12]
    for method,offset,color in zip(comparators,offsets,colors[:2]):
        row = differences[f"live_goal_minus_{method}"]
        for j,metric in enumerate(outcomes):
            result = row[metric]
            value = result["net_pp"]
            low,high = result["descriptive_95_pp"]
            # Plot the interval as its own geometric element even if it does not contain the point.
            paired.hlines(j+offset,low,high,color=color,lw=2)
            paired.scatter(value,j+offset,s=30,color=color,zorder=3,
                           label=f"vs {labels[methods.index(method)].lower()}" if j==0 else None)
    paired.axvline(0,color="#b2bbc2",linestyle="--",lw=1)
    paired.set(yticks=columns,yticklabels=metrics,xlabel="Live position change (percentage points)",
               title="Paired effect with raw-start intervals")
    paired.invert_yaxis()
    paired.legend(frameon=False,loc="upper center",bbox_to_anchor=(.5,-.16),ncol=2,fontsize=9)
    for axis in (totals,paired):
        axis.spines[["top","right"]].set_visible(False)
        axis.spines[["left","bottom"]].set_color("#b5bec9")
    fig.savefig(HERE/"deadline_results_publication.pdf")
    fig.savefig(HERE/"deadline_results_publication.png",dpi=180)
    plt.close(fig)


if __name__=="__main__":
    main()
