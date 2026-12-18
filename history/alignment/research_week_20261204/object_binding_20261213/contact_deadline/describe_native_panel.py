"""Write final paired outcome details and a publication plot after strict readback."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from continue_native import filehash, read

ARMS=("live_delayed","live_immediate","prior_immediate","original_immediate")
LABELS=("Live receiver\nArchived suffix","Live receiver\nImmediate replan",
        "Training prior\nImmediate replan","Original prefix\nImmediate replan")


def flips(rows,active,control):
    return Counter((r["arms"][control]["success"],r["arms"][active]["success"]) for r in rows)


def notation(stat):
    return f'{stat["paired_gain"]} gains, {stat["paired_loss"]} losses'


def plot(main,clean,out):
    fig,ax=plt.subplots(1,2,figsize=(8.1,3.1),sharey=True,layout="constrained")
    for sp,scope,title in zip(ax,(main,clean),("OOD development","Clean development"),strict=True):
        n=scope["n"]
        rates=np.array([scope["success"][a]/n for a in ARMS])*100
        bars=sp.bar(np.arange(4),rates,color=["#7899A8","#1F5D79","#8CA68B","#A3A7A8"],width=.65)
        sp.bar_label(bars,labels=[f"{scope['success'][a]}/{n}" for a in ARMS],fontsize=9,padding=2)
        sp.set_xticks(range(4),LABELS,fontsize=7)
        sp.set_ylim(0,108)
        sp.set_title(title,fontsize=11)
        sp.spines[["top","right"]].set_visible(False)
        sp.set_axisbelow(True)
        sp.grid(axis="y",color="#e1e6eb",linewidth=.65)
    ax[0].set_ylabel("Whole-task success (%)")
    fig.savefig(out.with_suffix(".pdf"))
    fig.savefig(out.with_suffix(".png"),dpi=200)
    plt.close(fig)


def describe(path):
    merged=read(path)
    assert merged["training_updates"]==merged["protected_cases_read"]==0
    main=merged["scopes"]["primary"]
    clean=merged["scopes"]["clean"]
    rows=merged["rows"]
    assert len(rows)==56 and main["n"]==48 and clean["n"]==8
    assert main["triggered"]+clean["triggered"]==50
    assert len({r["case"] for r in rows})==56
    start=[r for r in rows if r["category"]!="Clean"]
    nonfire=[r["case"] for r in rows if r["source"]=="unchanged_unobserved"]
    assert len(nonfire)==6 and all(len({r["arms"][a]["success"] for a in ARMS})==1
                                   for r in rows if r["case"] in nonfire)
    for control in (a for a in ARMS if a!="live_immediate"):
        count=flips(start,"live_immediate",control)
        change=main["paired"][control]
        assert (count[False,True],count[True,False])==(change["paired_gain"],change["paired_loss"])
    table="\n".join(
        f'| {name.replace(chr(10),", ")} | {main["success"][a]}/48 | {clean["success"][a]}/8 | '
        f'{main["observable_terminal"][a]["first_complete"]}/{main["triggered"]} | '
        f'{main["observable_terminal"][a]["other_complete"]}/{main["triggered"]} |'
        for a,name in zip(ARMS,LABELS,strict=True)
    )
    paired=[]
    for control,name in zip(ARMS,LABELS,strict=True):
        if control=="live_immediate":
            continue
        stats=main["paired"][control]
        lo,hi=stats["descriptive_interval_pp"]
        paired.append(f'- Versus {name.replace(chr(10),", ").lower()}, {notation(stats)} '
                      f'({stats["net_pp"]:+.2f} pp, paired descriptive interval [{lo:+.2f}, {hi:+.2f}]).')
    warnings=(
        "All 56 fixed exposed cases remain in the main denominator. Six cases without a verified common "
        "handoff retain their original outcome in each arm. The four comparisons use a frozen DiT4DiT policy "
        "and the same maximum 520-command budget. The live-receiver and training-prior correction prefixes "
        "both use the simulated held mug position. Live receiver position is also simulator truth. This scope "
        "isolates the switch and continuation, without establishing a deployable visual localization effect."
    )
    stable=main["same_live_prefix_with_stable_mug"]
    stage="\n".join(f'- {a} retained the first mug in {t["mug_retained"]}/{t["n"]} cases, with {t["full_task"]} compound successes.'
                    for a,t in stable.items())
    cats=[]
    for name in sorted({r["category"] for r in start}):
        subset=[r for r in start if r["category"]==name]
        cats.append("| "+name+" | "+" | ".join(f'{sum(r["arms"][a]["success"] for r in subset)}/{len(subset)}' for a in ARMS)+" |")
    content=f"""# Frozen native continuation on exposed development cases

{warnings}

| Condition | OOD compound success | Clean compound success | OOD first placement | OOD second placement |
| --- | ---: | ---: | ---: | ---: |
{table}

The last two columns use the OOD cases with valid directly observed placements. The 48 OOD cases cover two tasks and 16 raw physical starts under six visual or physical perturbation categories. Clustered intervals retain the different perturbations of each sampled raw start together. They are conditional on this exposed task set. The action changes after the switch can make the paired simulator trajectories diverge.

## Immediate replan from the current receiver prefix

{chr(10).join(paired)}

Among primary cases with a verified stable first mug at the common live-receiver handoff:

{stage}

## Perturbations

| Development category | Live receiver, suffix | Live receiver, replan | Training prior, replan | Original prefix, replan |
| --- | ---: | ---: | ---: | ---: |
{chr(10).join(cats)}

Per-case data and arithmetic are in [verified.csv](verified.csv) and [verified.json](verified.json). A repeated shadow packet at a recovery handoff adds zero physical commands. Original persisted rollout action hashes remain in their source folders. The report reruns no policy.

Final result fingerprint `{filehash(path)}`.
"""
    with path.with_name("findings.md").open("x") as stream:
        stream.write(content)
    plot(main,clean,path.with_name("continuation_success"))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("evidence",type=Path)
    describe(p.parse_args().evidence)
