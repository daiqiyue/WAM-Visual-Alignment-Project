"""Locate the specialist's real background wins using archived command streams."""

from collections import Counter
from pathlib import Path
import os
import sys

import numpy as np

from v33.common import ROOT, digest, now, sha, write
from v227_clean_metric_geometry.depth import read
from v291_refresh_failure_physics import replay as physics
from v291_refresh_failure_physics.goal_readback import trace as predicates
from .mix import ANCHOR, BASE, DONOR


PLAN=BASE/"physics_plan.json"
PREVIOUS=BASE.parent/"reports/native784_control_ceiling_20261121.json"


def freeze():
    original=ANCHOR/"verified_paired_10k_clean20_plus120.json"
    donor=DONOR/"paired_eval/20000/summary.json"
    label=physics.target_anchor.PLAN
    old=read(original); new=read(donor); past=read(PREVIOUS)
    assert old["complete_protocol"] and past["settings"]==37
    all_anchor={r["case_id"]:r for r in old["rows"] if r["suite"]=="plus"}
    specialist={r["case_id"]:r for r in new["rows"] if r["arm"]=="change_weighted_wrist" and r["suite"]=="plus"}
    assert len(all_anchor)==len(specialist)==120 and all_anchor.keys()==specialist.keys()
    targets=read(label)
    files={Path(__file__),BASE/"REPLAY_CPU.sbatch",Path(physics.__file__),label,original,donor,PREVIOUS}
    metrics={}
    entries=[]
    for case,a in all_anchor.items():
        b=specialist[case]
        assert all(a[k]==b[k] for k in ("case_id","task_index","suite","category","perturbation","policy_seed","init_state_id","protocol_sha256"))
        x=metrics.setdefault(a["category"],Counter()); x[(bool(a["candidate"]),bool(b["success"]))]+=1
        if a["category"]!="Background Textures" or a["candidate"] or not b["success"]:
            continue
        rec=targets["cases"][case]; spec=rec["case"]
        assert rec["actions_sha256"]==sha(rec["actions"]) and rec["success"] is False and rec["steps"]==520
        assert sha(rec["trace"])==targets["sources"][rec["trace"]]
        meta=Path(b["metadata"])
        assert sha(meta)==b["metadata_sha256"]
        record=physics.artifact(meta.parent,True,b["steps"],b["executed_action_array_sha256"],spec)
        files.update(map(Path,(rec["actions"],rec["trace"],rec["bddl"],rec["init"],spec["canonical_start_reference"])))
        files.update(meta.parent/f for f in ("metadata.json","actions.npy","initial_sim_state.npy","raw_initial_state_guard.json","canonical_start_guard.json"))
        entries.append(dict(case=spec,target=rec["target"],bddl=rec["bddl"],initial=rec["init"],reference=rec,donor=record))
    assert len(entries)==4
    cohorts={}
    for cat,x in metrics.items():
        cases=[k for k,r in all_anchor.items() if r["category"]==cat]
        assert len(cases)==sum(x.values())==40
        historical={c for c in cases if any(past["rows"][c].values())}
        combined=historical|{c for c in cases if specialist[c]["success"]}
        cohorts[cat]=dict(anchor=x[True,True]+x[True,False],donor=x[True,True]+x[False,True],
            donor_only=x[False,True],anchor_only=x[True,False], prior_archive_union=len(historical),
            expanded_archive_union=len(combined),added_archive_coverage=sorted(combined-historical))
    p=dict(utc=now(), scope="all 4 donor-only background successes; original commands and postwarm state only",
           scores=cohorts, cases=entries,sources={str(f):sha(f) for f in files},no_new_rollouts=True,no_fit=True)
    p["identity_sha256"]=digest(p)
    assert not PLAN.exists();write(PLAN,p)


def anchor_event(entry):
    src=entry["reference"]
    raw=read(src["trace"]); step=raw["samples"]; i=raw["subjects"].index(entry["target"])
    xyz=np.asarray([v[2][i] for v in step]); assert len(step)==src["steps"]+1 and not all(step[-1][-1])
    close=np.asarray([bool(r[0]) and r[1][i]==3 for r in step[1:]])
    grasp=physics.first(np.convolve(close.astype(int),np.ones(3,dtype=int),"valid")==3)
    return dict(first_contact=physics.first(np.asarray([r[1][i]!=0 for r in step])),
                sustained_bilateral=grasp+1 if grasp is not None else None,
                moved_2cm=physics.first(np.linalg.norm(xyz-xyz[0],axis=1)>.02),
                steps=src["steps"],goal_steps=[physics.first(c) for c in np.asarray([r[-1] for r in step]).T],
                trace=src["trace"],sha256=sha(src["trace"]))


def run():
    from simulator_logging import prepare_simulator_logging

    assert os.environ.get("CUDA_VISIBLE_DEVICES")==""
    p=read(PLAN);assert p["identity_sha256"]==digest({k:v for k,v in p.items() if k!="identity_sha256"})
    assert all(sha(f)==h for f,h in p["sources"].items())
    dest=BASE/f"CPU_{os.environ['SLURM_JOB_ID']}";dest.mkdir()
    os.environ["LIBERO_CONFIG_PATH"]=str(ROOT/"phase1/configs/libero")
    sys.path.insert(0,str(physics.VENDOR))
    prepare_simulator_logging(dest)
    records=[]
    for entry in p["cases"]:
        case=entry["case"]["case_id"]; target=entry["target"]
        path=dest/f"{case}.json"
        e=physics.simulate(entry,entry["donor"],path)
        donor=dict(e,trace=str(path),sha256=sha(path)); anchor=anchor_event(entry)
        dp=predicates(donor,target); ap=predicates(anchor,target)
        assert dp["all_at_stop"] and not ap["all_at_stop"]
        records.append(dict(case=case,target=target,anchor=anchor,donor=donor,anchor_goals=ap,donor_goals=dp))
        print("ARCHIVED_SPECIALIST_WIN",case,[(r["sustained_bilateral"],r["moved_2cm"]) for r in (anchor,donor)],flush=True)
    output=BASE/"physics_verified.json";assert not output.exists()
    write(output,dict(utc=now(),plan=p["identity_sha256"],cases=records,previous_coverage=p["scores"],
                      scored_rollouts_added=0,optimizer_updates=0,only_archived_actions=True))


if __name__=="__main__":
    {"freeze":freeze,"run":run}[sys.argv[1]]()
