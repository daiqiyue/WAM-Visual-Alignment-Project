"""Independently recount scores and diagnose how strongly the spatial prior predicts identity."""

from collections import defaultdict
from math import dist,log
from statistics import mean

import numpy as np

from binding import ARMS,HERE,LOCK,wide


def main():
    result=wide.read(HERE/"verified.json")
    weights=wide.read(HERE/"weights.json")
    assert result["checkpoint"]==wide.digest(HERE/"weights.json")
    assert result["lock"]==weights["lock"]==wide.digest(LOCK)
    assert result["plus_training_inputs"]==result["protected_cases_read"]==result["new_policy_scores"]==0
    records=result["rows"]
    parent=wide.read(wide.HERE/"verified.json")
    pre={(r["task"],r["episode"],r["frame"],r["role"]):r for r in parent["rows"]}
    source=wide.read(wide.HERE/"lock.json")
    split={r["episode_index"]:r["split"] for r in wide.read(wide.SPLIT)["episodes"]}
    pair_details=[]
    balanced_all=defaultdict(list)
    previous_error_difference=0.
    for row in records:
        task,episode,role=row["task"],row["episode"],row["role"]
        assert split[episode]=="validation"
        previous=pre[(task,episode,row["frame"],role)]
        previous_error_difference=max(previous_error_difference,
            abs(previous["error_cm"]["wide_fit"]-row["errors_cm"]["location"]))
        for arm in ARMS:
            error=100*dist(row["predictions"][arm][:2],row["xy"])
            assert abs(error-row["errors_cm"][arm])<1e-9
        balanced_all[episode].append(row)
        if not row["paired"]:
            continue
        points=np.asarray(row["candidate_locations"])
        bound=source["bounds"][str(task)]
        grid=wide.lattice(np.asarray(bound["low"]),np.asarray(bound["high"]))
        model=weights["models"][str(task)][role]
        prior=wide.kernel_prior(grid,np.asarray(model["prior_positions"]))
        chosen=np.linalg.norm(grid[None]-points[:2,None],axis=2).argmin(axis=1)
        prior_margin=log(prior[chosen[0]]/prior[chosen[1]])
        for arm in ARMS:
            assert (row["margin"][arm]>0)==bool(row["visual_choice"][arm])
            assert (row["margin"][arm]+prior_margin>0)==bool(row["with_prior_choice"][arm])
            assert (100*dist(row["predictions"][arm][:2],points[1,:2])<row["errors_cm"][arm])==bool(row["wrong_object"][arm])
        pair_details.append(dict(task=task,episode=episode,frame=row["frame"],role=role,prior_log_odds=prior_margin,
                                 visual_choice=row["visual_choice"],wrong_object=row["wrong_object"]))
    assert len(records)==151 and len(balanced_all)==69
    assert previous_error_difference<1e-5
    for arm in ARMS:
        recomputed=mean(mean(row["errors_cm"][arm] for row in rows) for rows in balanced_all.values())
        assert abs(recomputed-result["location"]["errors_cm"][arm])<1e-10
    assert len(pair_details)==result["pairs"]["rows"]
    table={}
    for key,rows in (("all",pair_details),("prior_ambiguous",[r for r in pair_details if abs(r["prior_log_odds"])<log(2)]),
                     ("prior_prefers_other",[r for r in pair_details if r["prior_log_odds"]<0])):
        groups=defaultdict(list)
        for row in rows:
            groups[row["episode"]].append(row)
        stat=dict(rows=len(rows),episode_count=len(groups),tasks=sorted({r["task"] for r in rows}))
        if groups:
            stat["prior_only"]=mean(mean(r["prior_log_odds"]>0 for r in rs) for rs in groups.values())
            for metric in ("visual_choice","wrong_object"):
                stat[metric]={arm:mean(mean(r[metric][arm] for r in rs) for rs in groups.values()) for arm in ARMS}
        else:
            stat.update(prior_only=None,visual_choice=None,wrong_object=None)
        table[key]=stat
    initial=table["all"]
    for metric in ("visual_choice","wrong_object"):
        for arm in ARMS:
            assert abs(result["pairs"][metric][arm]-initial[metric][arm])<1e-10
    summary=dict(source=wide.digest(HERE/"verified.json"),checked_rows=len(records),
                 clean_episodes=len(balanced_all),original_control_reproduced=True,prior_strata=table,
                 original_point_error_difference_cm=previous_error_difference,zero_additional_policy_rollouts=True)
    wide.write(HERE/"independent.json",dict(summary,pair_details=pair_details))
    print(summary,flush=True)


if __name__=="__main__":
    main()
