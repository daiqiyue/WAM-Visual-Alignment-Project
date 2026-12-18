"""Measure supervision support across shorter legal motion horizons on the same clean frames."""
from collections import Counter,defaultdict
import json

from deadline_label_support import COMMAND_CAP,HERE,load

HORIZONS = (0,1,2,4,8,12)


def run():
    readiness,readiness_hash = load("deadline_label_support.json")
    motion,motion_hash = load("clean_motion.json")
    alpha = {r["task"]:r["coefficient_m_per_unit"]
             for r in motion["comparisons"] if r["horizon"] == 8}
    counts = defaultdict(Counter)
    records = []
    for item in readiness["rows"]:
        limit = item["lead"]
        labels = {}
        for horizon in HORIZONS:
            if horizon>limit:
                continue
            budget_cm = 100 * alpha[item["task"]] * COMMAND_CAP * horizon
            fits = item["true_required_cm"] <= item["radius_cm"]+budget_cm
            labels[str(horizon)] = fits
            group = counts[(item["split"],limit,horizon)]
            group["windows"] += 1
            group["within"] += fits
            group["outside"] += not fits
        assert list(labels.values()) == sorted(labels.values())
        records.append(dict(split=item["split"],episode=item["episode"],lead=limit,
                            task=item["task"],eligible=labels))
    switches = {}
    for split in ("train","validation"):
        group = [r for r in records if r["split"]==split]
        switches[split] = dict(original_episodes=len({r["episode"] for r in group}),
                               episodes_with_a_sign_change=len({r["episode"] for r in group
                                   if len(set(r["eligible"].values()))>1}))
    result = dict(sources={"deadline_label_support.json":readiness_hash,"clean_motion.json":motion_hash},
                  no_new_images=True,no_perturbed_training_inputs=True,
                  method="reassess geometric proxy under shorter legal budgets on unchanged frames",
                  counts=[dict(split=s,lead=l,horizon=h,**x) for (s,l,h),x in sorted(counts.items())],
                  unique_episodes=switches,rows=records)
    with (HERE/"short_budget_support.json").open("x") as outfile:
        json.dump(result,outfile,indent=2,allow_nan=False)
    for k,row in counts.items():
        if k[0]=="train" and k[1]>0:
            print(k,dict(row))
    print(switches)


if __name__ == "__main__":
    run()
