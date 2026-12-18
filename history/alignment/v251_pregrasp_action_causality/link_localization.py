"""Relate matched wrist localization to action stability without fitting Plus data."""

import numpy as np
from scipy.stats import spearmanr

from v33.common import now, sha, write
from v227_clean_metric_geometry.depth import read
from v249_background_target_localization.diagnose import PLAN as START_PLAN
from v250_background_pregrasp_replay import registered_score as registered
from .diagnose import BASE, PLAN


TILE = 256/14


def summary(rows):
    if not rows:
        return dict(pairs=0)
    return dict(pairs=len(rows), tasks=len({r["task"] for r in rows}),
                median_native_translation_drift=float(np.median([r["ood_motion"] for r in rows])),
                median_wrist_restored_translation_drift=float(np.median([r["wrist_restored_motion"] for r in rows])),
                median_native_pixel_error=float(np.median([r["native_error_px"] for r in rows])),
                median_dino_pixel_error=float(np.median([r["dino_error_px"] for r in rows])))


def run():
    track = registered.BASE/"verified_registered.json"
    action = BASE/"verified.json"
    jobs = dict(line.split("=") for line in (registered.BASE/"registered_submission.txt").read_text().splitlines())
    raw = registered.BASE/f"REGISTERED_{jobs['gpu']}"/"completed.json"
    fits, commands, localization = map(read,(track,action,raw))
    assert fits["status"]==commands["status"]=="completed" and fits["source_sha256"]==sha(raw)
    assert not localization["plus_assets_retained"] and commands["training_updates"]==commands["new_policy_rollouts"]==0
    historical = read(START_PLAN)["cases"]
    paired = {(r["case"],r["lead"]):r for r in commands["rows"]}
    assert len(paired)==len(localization["rows"])==80
    table=[]
    for l in localization["rows"].values():
        a=paired[l["case"],l["lead"]]
        g=l["geometry"]["wrist_image"]
        assert a["task"]==l["task"] and g["camera_exact"] and g["mask_exact"]
        data=l["views"]["wrist_image"]
        if data["prior"]["background_error_px"] is None:
            continue
        native,dino=(data[key] for key in ("prior_native","prior_dino"))
        x=a["metrics"]
        table.append(dict(case=l["case"],lead=l["lead"],task=l["task"], historical_success=historical[l["case"]]["background_success"],
                          native_error_px=native["background_error_px"],dino_error_px=dino["background_error_px"],
                          dino_drift_px=dino["argmax_drift_px"],native_drift_px=native["argmax_drift_px"],
                          ood_motion=x["ood"]["translation"],wrist_restored_motion=x["restore_wrist"]["translation"],
                          external_restored_motion=x["restore_external"]["translation"]))
    groups={}
    for lead in sorted({r["lead"] for r in table}):
        rows=[r for r in table if r["lead"]==lead]
        groups[lead]=dict(all=summary(rows), dino_within_one_visual_cell=summary([r for r in rows if r["dino_error_px"]<=TILE]),
                          dino_outside_one_visual_cell=summary([r for r in rows if r["dino_error_px"]>TILE]),
                          historical_failure=summary([r for r in rows if not r["historical_success"]]),
                          historical_success=summary([r for r in rows if r["historical_success"]]),
                          descriptive_spearman={key:float(spearmanr([r[key] for r in rows],[r["ood_motion"] for r in rows]).statistic)
                                                for key in ("native_error_px","dino_error_px","native_drift_px","dino_drift_px")
                                                if len({r[key] for r in rows})>1})
    out=BASE/"localization_action_link.json"
    assert not out.exists()
    write(out,dict(utc=now(),status="completed_descriptive_only",pairs=len(table),pixel_cell=TILE,
                   new_training=0,new_rollouts=0,groups=groups,rows=table,
                   sources={str(path):sha(path) for path in (track,action,raw,PLAN,START_PLAN)}))
    print(groups,flush=True)


if __name__=="__main__":
    run()
