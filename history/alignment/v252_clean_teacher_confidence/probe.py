"""Calibrate wrist teacher usefulness from clean episodes, out of episode."""

from argparse import ArgumentParser
from collections import defaultdict
import os
from pathlib import Path

import numpy as np

from v33.common import digest, now, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v182_joint_object_localization.probe import GRID, predict, ridge, visual_design, weight_by_episode
from v227_clean_metric_geometry.depth import read
from v246_pregrasp_target_localization import recover_and_compare as source
from v248_wrist_target_residual.qualify import AUDIT_JOB, TEACHER_JOB, residual_fit


BASE=Path(__file__).resolve().parent
PLAN=BASE/"plan.json"


def freeze():
    assert not PLAN.exists()
    clean, prior=source.checked()
    proof=source.BASE/"verified_comparison.json"
    assert read(proof)["status"]=="completed"
    files=(Path(__file__),BASE/"SCREEN_CPU.sbatch",source.PLAN,source.measure.PLAN,proof)
    p=dict(utc=now(),source_plan=prior["identity_sha256"],original=clean["identity_sha256"],clean_only=True,
           fitting="predict improvement of DINOv2 correction in pixels, using features from episode-out-of-fold fits",
           confidence_features="score map headroom, peak displacement, correction amplitude, task, current proprio, elapsed frame",
           fixed_gate="use DINOv2 correction iff predicted pixel improvement > 0",
           labels_only="actual target coordinates and event bands", frozen_validation_split=True,
           metrics="episode-weighted center error, gate rate, and comparison vs always applying correction and prior",
           sources={str(f):sha(f) for f in files})
    p["identity_sha256"]=digest(p)
    write(PLAN,p)
    print(p["identity_sha256"],flush=True)


def load(original,split,path):
    ids=[i for i,r in enumerate(original["rows"][split]) if "wrist_image" in r["views"]]
    rows=[original["rows"][split][i] for i in ids]
    with np.load(path,allow_pickle=False) as d:
        states,visual=d["states"][ids],d["dinov2"][ids,1].astype(np.float32)
    episode=np.array([r["window"]["episode_index"] for r in rows])
    coords=np.array([r["views"]["wrist_image"]["target"]["center"] for r in rows])
    soft=np.exp(-np.square(coords[:,None]-GRID).sum(-1)/(2*(.65/14)**2))
    return dict(rows=rows,states=states,visual=visual,episode=episode,coords=coords,soft=soft)


def fit_maps(train,selector,states,visual):
    x,y,v,ep=(train[name][selector] for name in ("states","soft","visual","episode"))
    prior=predict(states,ridge(x,y,weight_by_episode(ep),.1))
    correction=predict(visual_design(visual).reshape(-1,192),residual_fit(x,y,v,ep)).reshape(-1,196)
    return prior,correction


def design(states,prior,correction):
    combined=prior+correction
    i,j=prior.argmax(1),combined.argmax(1)
    rows=np.arange(len(i))
    separation=np.linalg.norm(GRID[i]-GRID[j],axis=1)
    order=np.sort(combined,axis=1)
    return np.c_[states,separation,order[:,-1]-order[:,-2],prior[rows,i]-prior[rows,j],
                 correction[rows,j]-correction[rows,i],np.sqrt(np.square(correction).mean(1)),order[:,-1]]


def errors(prior,correction,coords):
    return tuple(256*np.linalg.norm(GRID[z.argmax(1)]-coords,axis=1) for z in (prior,prior+correction))


def measure(selected,result,episodes):
    groups=defaultdict(list)
    for i in np.flatnonzero(selected):
        groups[episodes[i]].append(i)
    if not groups:
        return dict(windows=0)
    m={k:np.array([v[indices].mean() for indices in groups.values()]) for k,v in result.items()}
    draws=np.random.default_rng(252).integers(0,len(groups),(10000,len(groups)))
    return dict(windows=int(selected.sum()),episodes=len(groups),mean={k:float(v.mean()) for k,v in m.items()},
                selected_minus95={k:np.quantile((m["selected"]-m[k])[draws].mean(1),(.025,.975)).tolist()
                                  for k in ("prior","dinov2_always")})


def run():
    p=read(PLAN)
    assert p["identity_sha256"]==digest({k:v for k,v in p.items() if k!="identity_sha256"})
    assert p["clean_only"] and all(sha(path)==h for path,h in p["sources"].items())
    original,old=source.checked()
    assert original["identity_sha256"]==p["original"] and old["identity_sha256"]==p["source_plan"]
    slurm_done(AUDIT_JOB)
    slurm_done(TEACHER_JOB)
    archive=source.BASE/f"comparison_GPU_{TEACHER_JOB}"
    receipt=read(archive/"completed.json")
    files={s:archive/f"{s}.npz" for s in ("train","validation")}
    assert all(sha(f)==receipt["sources"][str(f)] for f in files.values())
    train,held=(load(original,split,files[split]) for split in files)
    episode=train["episode"]
    assert not set(episode)&set(held["episode"])
    fold=np.searchsorted(np.unique(episode),episode)%5
    a,b=np.empty_like(train["soft"]),np.empty_like(train["soft"])
    for j in range(5):
        target=fold==j
        a[target],b[target]=fit_maps(train,~target,train["states"][target],train["visual"][target])
    ea,eb=errors(a,b,train["coords"])
    weight=weight_by_episode(episode)
    fit=ridge(design(train["states"],a,b),(ea-eb)[:,None],weight,1.)
    va,vb=fit_maps(train,np.ones(len(episode),dtype=bool),held["states"],held["visual"])
    v1,v2=errors(va,vb,held["coords"])
    confidence=predict(design(held["states"],va,vb),fit).ravel()
    choose=confidence>0
    result=dict(prior=v1,dinov2_always=v2,selected=np.where(choose,v2,v1),selected_fraction=choose.astype(float),
                oracle=np.minimum(v1,v2))
    scopes={"all":measure(np.ones(len(v1),dtype=bool),result,held["episode"])}
    for lo,hi in source.measure.BANDS:
        selected=np.array([r["lead_band"]==[lo,hi] for r in held["rows"]])
        scopes[f"{lo}_{hi}"]=measure(selected,result,held["episode"])
    report=BASE/"verified.json"
    assert not report.exists()
    write(report,dict(utc=now(),job=os.environ["SLURM_JOB_ID"],plan=p["identity_sha256"],clean_only=True,
         training_episodes=len(set(episode)),training_windows=len(episode),new_rollouts=0,policy_parameter_updates=0,
         heldout=scopes,rows=[dict(window=r["window"],lead_band=r["lead_band"],predicted_gain=float(confidence[i]),
                                  measured_prior_px=float(v1[i]),measured_dino_px=float(v2[i]),teacher_used=bool(choose[i]))
                              for i,r in enumerate(held["rows"])]))
    print(scopes,flush=True)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("freeze","run"))
    freeze() if p.parse_args().stage=="freeze" else run()
