"""Verify actual comparable optimizer updates and held-out spatial measurements."""

from collections import defaultdict
from pathlib import Path
import argparse

import numpy as np

from v33.common import now, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v216_contact_direct.live_readback import json_lines
from v227_clean_metric_geometry.depth import read

from . import train


def compare(candidate, reference):
    episode_rows=defaultdict(list)
    fields=("mae","first_four","spatial")
    for a,b in zip(candidate,reference,strict=True):
        assert all(a[k]==b[k] for k in ("index","key","episode"))
        episode_rows[a["episode"]].append([[q[k] for k in fields] for q in (a,b)])
    groups=np.asarray([np.mean(v,axis=0) for v in episode_rows.values()])
    assert groups.shape==(71,2,3) and np.isfinite(groups).all()
    draws=np.random.default_rng(331).integers(71,size=(10000,71))
    delta=groups[:,0]-groups[:,1]
    limits=np.quantile(delta[draws].mean(1),[.025,.975],axis=0).T
    return {k:dict(candidate=float(groups[:,0,j].mean()),reference=float(groups[:,1,j].mean()),
                   delta95=limits[j].tolist()) for j,k in enumerate(fields)}


def verify(smoke,full):
    for job in smoke,full:
        slurm_done(job)
    p=train.checked()
    start=train.BASE/f"GPU_{smoke}_smoke"
    out=train.BASE/f"GPU_{full}_full"
    completed=out/"completed.json"
    data=read(completed)
    assert data["plan"]==p["identity_sha256"] and data["actual_updates"]==5000
    assert data["restore_exact"] and data["no_teacher_in_policy"] and data["only_original_clean"]
    assert data["coverage"]["unique_episodes"]==308 and data["shared_writes"]==0
    assert sha(out/"updates.jsonl")==data["trace_sha256"]
    receipt=data["point"]["receipt"]
    assert data["point"]["step"]==15000 and sha(receipt["path"])==receipt["sha256"]
    trace=json_lines(out/"updates.jsonl")
    archive=json_lines(train.baseline.NATIVE/"updates.jsonl")
    assert trace[:train.SMOKE]==json_lines(start/"updates.jsonl")
    assert len(trace)==len(p["schedule"])==5000
    for i,(r,c,spec) in enumerate(zip(trace,archive,p["schedule"],strict=True)):
        assert r["step"]==c["step"]==spec["index"]+1 and r["key"]==c["key"]==spec["key"]
        if i<4:
            assert r["action"]==c["action"] and r["video"]==c["video"]
        assert (r["spatial"] is not None)==(i>=3)
    first=trace[3]["gradient"]
    assert first["video_lora"]>0 and first["future_direct_zero"] and len(first["current_cells"])==8
    endpoint=read(out/"validation_15000.json")
    native=read(out/"matched_validation_15000.json")
    initial=read(out/"initial.json")
    assert len(endpoint)==len(native)==len(initial)==142
    metrics=compare(endpoint,native)
    curves={step:compare(read(out/f"validation_{step}.json"),initial) for step in train.MILESTONES}
    dst=train.BASE/"verified.json"
    assert not dst.exists()
    write(dst,dict(utc=now(),plan=p["identity_sha256"],actual_updates=5000,updated_clean_episodes=308,
                    isolated_clean_validation_episodes=71,complete_restore=True,only_original_clean=True,
                    no_teacher_in_policy=True,training_job=full,smoke_job=smoke,
                    point=data["point"],matched_point=p["control"],no_new_rollouts=True,
                    first_auxiliary_gradient=first,metrics_vs_matched=metrics,curves_vs_initial=curves,
                    sources={str(f):sha(f) for f in (completed,out/"updates.jsonl",out/"validation_15000.json",
                              out/"matched_validation_15000.json",out/"initial.json")}))
    print("COMPLETE_SPATIAL_TRAINING",metrics,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("smoke")
    parser.add_argument("full")
    args=parser.parse_args()
    verify(args.smoke,args.full)
