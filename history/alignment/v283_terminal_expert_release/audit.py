"""Diagnose missing release labels with recorded clean commands and observed aperture."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import json

import numpy as np

from v33.common import ROOT, digest, now, sha, write
from v128_clean_motion_prior.retrieval import read_episode
from v227_clean_metric_geometry.depth import read
from v161_clean_placement_tracks import mine
from v276_expert_release_waypoint import readout

BASE = Path(__file__).resolve().parent
PLAN = BASE / "plan.json"
RESULT = BASE / "verified.json"
APERTURE_INCREASE_M = .015


def outcomes(actions, states):
    closed = actions[:,6] == 0
    assert np.isin(actions[:,6],(0,1)).all()
    aperture = np.abs(states[:,6]-states[:,7])
    original = set(mine.releases(states,actions))
    for index in np.flatnonzero(closed[:-1] & ~closed[1:])+1:
        r = int(index)
        before = 0
        for v in closed[:r][::-1]:
            if not v:
                break
            before += 1
        after = 0
        for v in closed[r:]:
            if v:
                break
            after += 1
        if before < 24 or r + 4 >= len(states) or after < 4:
            continue
        closed_width = float(np.median(aperture[r-4:r]))
        live = min(18, after, len(states)-r-1)
        aperture_rise = float(aperture[r+1:r+live+1].max()-closed_width)
        right_censored = r+18 >= len(states) and r+after == len(states)
        label = r in original
        extra = right_censored and aperture_rise >= APERTURE_INCREASE_M
        assert not (label and extra)
        yield dict(event=int(r), original=label, terminal_candidate=extra, right_censored=right_censored,
                   followed_by_reclose=r+after<len(closed), aperture_rise_mm=aperture_rise*1000, observed_open_steps=after)


def fixture():
    a = np.ones((50,7))
    a[2:42,6] = 0
    s = np.zeros((50,8))
    s[46:,6] = .01
    s[46:,7] = -.01
    real, = outcomes(a,s)
    assert real["terminal_candidate"] and not real["original"]
    assert json.loads(json.dumps(real)) == real
    s[:,6:] = 0
    assert not next(outcomes(a,s))["terminal_candidate"]


def freeze():
    fixture()
    assert not PLAN.exists()
    prior = read(readout.LABELS)
    assert prior["original_clean_only"] and len(prior["parquet_sha256"]) == 379
    files = (Path(__file__), BASE/"AUDIT_CPU.sbatch", readout.LABELS, readout.PLAN, Path(mine.__file__), ROOT/"dataset_split_v3.json")
    plan = dict(utc=now(), only_original_clean=True, released_threshold_m=APERTURE_INCREASE_M,
                terminal_rule="same 24 prior closed steps, followed by at least four recorded open commands, no reclose "
                              "before terminal, <18 available future observations, measured aperture increase at least 15mm",
                retain_stored_original_scope=True, true_object_outcome_not_assumed=True, new_policy_rollouts=0,
                sources={str(f):sha(f) for f in files})
    plan["identity_sha256"]=digest(plan)
    write(PLAN,plan)
    print(plan["identity_sha256"],flush=True)


def run():
    from v6.data import Windows

    fixture()
    p = read(PLAN)
    assert p["identity_sha256"] == digest({k:v for k,v in p.items() if k!="identity_sha256"})
    assert p["only_original_clean"] and all(sha(f)==h for f,h in p["sources"].items())
    prior = read(readout.LABELS)
    all_rows, targets = [], []
    for part in ("train","validation"):
        api = Windows(part)
        for ep in api.episodes:
            n,t = (ep[k] for k in ("episode_index","task_index"))
            file=api.root/f"data/chunk-000/episode_{n:06d}.parquet"
            assert sha(file)==prior["parquet_sha256"][str(file)]
            state,action = read_episode(api,ep)
            events = list(outcomes(action,state))
            for event in events:
                if not event["terminal_candidate"]:
                    continue
                r = event["event"]
                for lead in readout.LEADS:
                    frame = r-lead
                    if frame < 8:
                        continue
                    row=readout.example(n,t,part,frame,r,state)
                    if np.linalg.norm(row["target_m"])>=.015:
                        targets.append(row)
            all_rows.append(dict(episode=n, split=part, task=t, events=events))
    summary={}
    for part in ("train","validation"):
        by_task={}
        for task in range(10):
            examples=[e for e in all_rows if (e["split"],e["task"])==(part,task)]
            new_labels=[r for r in targets if (r["window"]["split"],r["window"]["task_index"])==(part,task)]
            events=[v for e in examples for v in e["events"]]
            note=Counter(k for e in events for k in ("original","terminal_candidate","right_censored","followed_by_reclose") if e[k])
            by_task[str(task)]=dict(episodes=len(examples), event_counts=dict(note), extra_label_windows=len(new_labels),
                                  extra_label_episodes=len({r["window"]["episode_index"] for r in new_labels}))
        summary[part]=by_task
    assert len(all_rows)==379 and not RESULT.exists()
    write(RESULT,dict(utc=now(),status="completed",plan=p["identity_sha256"],summary=summary,records=all_rows,
                      possible_new_targets=targets,new_policy_rollouts=0))
    print(summary,flush=True)


if __name__=="__main__":
    a=ArgumentParser(description=__doc__)
    a.add_argument("stage",choices=("freeze","run"))
    freeze() if a.parse_args().stage=="freeze" else run()
