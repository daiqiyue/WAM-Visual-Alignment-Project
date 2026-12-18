"""Render terminal support coverage on unmodified clean training demonstrations."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parent


def draw():
    j=json.loads((HERE/"clean_phase_panel_verified.json").read_bytes())
    colors=("#35758A","#86a3ab","#c1c9ce","#a34f2e")
    labels=("8+ detached frames","2–7 detached frames","1 detached frame","Still in finger contact")
    roles=[
        ("All roles",j["summary"]),
        ("Book in caddy",j["roles"]["9/in/black_book_1/desk_caddy_1_back_contain_region"]),
        ("Pudding by plate",j["roles"]["1/on/chocolate_pudding_1/living_room_table_plate_right_region"]),
        ("Second mug on plate",j["roles"]["0/on/white_yellow_mug_1/plate_2"]),
        ("First mug on plate",j["roles"]["0/on/porcelain_mug_1/plate_1"]),
    ]
    fig,ax=plt.subplots(figsize=(10.3,3.75),layout="constrained")
    for index,(label,values) in enumerate(roles):
        if index==0:
            total=values["terminal_positive_events"]
            long,short,touched=(values[k] for k in (
                "sustained_positive_events","short_positive_tail_events","terminal_positive_with_contact"))
        else:
            total=values["terminal_predicate"]
            long,short,touched=(values[k] for k in ("sustained","short_observed_tail","terminal_true_with_contact"))
        tiny=total-long-short-touched
        assert tiny>=0
        x=0
        for c,desc,color in zip((long,short,tiny,touched),labels,colors):
            if c==0:
                continue
            width=100*c/total
            ax.barh(index,width,left=x,height=.62,color=color,label=desc if index==0 else None)
            if width>=7:
                ax.text(x+width/2,index,str(c),va="center",ha="center",
                        color="white" if color in (colors[0],colors[-1]) else "#172333",
                        fontsize=10,fontweight="bold")
            x+=width
        ax.text(101,index,f"n = {total}",va="center",color="#344353",fontsize=9)
    ax.set_yticks(range(len(roles)),[r[0] for r in roles])
    ax.invert_yaxis()
    ax.set(xlim=(0,113),xticks=[0,25,50,75,100],
           xlabel="Share of recorded terminal task-predicate positives (%)",
           title="Goal attainment and observed detached placement in clean demonstrations")
    ax.xaxis.grid(alpha=.18)
    ax.set_axisbelow(True)
    ax.spines[["top","right","left"]].set_visible(False)
    ax.legend(loc="upper center",bbox_to_anchor=(.47,-.18),ncol=4,frameon=False,fontsize=8.5)
    fig.savefig(HERE/"clean_phase_censoring.pdf")
    fig.savefig(HERE/"clean_phase_censoring.png",dpi=190)
    plt.close(fig)


if __name__=="__main__":
    draw()
