"""Compare two localization radii under the exact same clean visual experience."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path
import os

import numpy as np
from binding import ARMS, HERE, fit_models, visibility, wide

LOCK=HERE/"precision_lock.json"
NEAR=.015
FAR=.04
ANGLES=np.arange(8)*np.pi/4
UNITS=np.column_stack([np.cos(ANGLES),np.sin(ANGLES),np.zeros(8)])
NAMES={"location":"location","empty_rank":"far_rank","object_rank":"near_rank"}


def freeze():
    parent=wide.read(HERE/"lock.json")
    check=wide.read(HERE/"independent.json")
    assert check["source"]==wide.digest(HERE/"verified.json")
    assert all(wide.digest(p)==h for p,h in parent["inputs"].items())
    source=dict(parent["inputs"])
    for p in (HERE/"precision.py",HERE/"precision_protocol.md",HERE/"precision.sh",HERE/"independent.json"):
        source[str(p)]=wide.digest(p)
    wide.write(LOCK,dict(sources=source,data=parent["clean_plan"],near=NEAR,far=FAR,plus_training_inputs=0,protected_cases_read=0))
    print("Locked centimeter-scale comparisons",flush=True)


def probes(row,grid,cameras):
    y=row["truth"]
    points=np.vstack([y,y+UNITS*NEAR,y+UNITS*FAR])
    v=visibility(points,row["pose"],cameras)
    usable=np.flatnonzero(np.all(v[1:9]==v[0],axis=1)&np.all(v[9:]==v[0],axis=1)) if v[0].any() else np.array([],dtype=int)
    if not len(usable):
        return None
    x,_=wide.candidate_features(grid,row["pose"],cameras,points)
    return x,usable


def tally(rows):
    episodes=defaultdict(list)
    for r in rows:
        episodes[r["episode"]].append(r)
    n={name:dict(mean_cm=0.,within_1cm=0.,within_2cm=0.,within_3cm=0.) for name in NAMES.values()}
    for name in n:
        stacks=[np.array([r["errors_cm"][name] for r in v]) for v in episodes.values()]
        n[name]["mean_cm"]=float(np.mean([e.mean() for e in stacks]))
        for threshold in (1,2,3):
            n[name][f"within_{threshold}cm"]=float(np.mean([(e<=threshold).mean() for e in stacks]))
    return dict(rows=len(rows),episodes=len(episodes),metrics=n)


def run():
    assert os.environ.get("SLURM_JOB_ID")
    proof=wide.read(LOCK)
    assert all(wide.digest(p)==d for p,d in proof["sources"].items())
    assert proof["plus_training_inputs"]==proof["protected_cases_read"]==0
    bank=wide.read(proof["data"])
    roles=wide.read(wide.SCENE)
    split=wide.read(wide.SPLIT)["episodes"]
    names={r["task_index"]:r["instruction"] for r in split if r["split"]=="train"}
    cal=wide.read(wide.CAMERAS)["camera_calibration"]
    outcomes=[]
    weights={}
    coverage=Counter()
    for task in range(10):
        name=str(task)
        camera=cal[names[task]]["geometry"]
        p,q=[Path(bank[k][name]) for k in ("early","late")]
        with np.load(p.with_name("grids.npz"),allow_pickle=False) as f:
            early=f["grids"]
        with np.load(q.with_name("grids.npz"),allow_pickle=False) as f:
            late=f["grids"]
        entries,_=wide.join(task,wide.read(p.with_name("rows.json")),wide.read(q.with_name("rows.json")),roles[name],camera,early)
        bounds=bank["bounds"][name]
        stages=wide.lattice(np.asarray(bounds["low"]),np.asarray(bounds["high"]))
        weights[name]={}
        for role,records in entries.items():
            train=[r for r in records if r["split"]=="train"]
            val=[r for r in records if r["split"]=="validation"]
            contrast={}
            for j,r in enumerate(train):
                candidate=probes(r,late[r["i"]],camera)
                if candidate is None:
                    continue
                feat,valid=candidate
                angle=valid[(r["episode"]+r["frame"]//8)%len(valid)]
                contrast[j]={"x":feat[[0,1+angle,9+angle]].astype(float)}
            coverage["train"]+=len(train)
            coverage["train_contrast"]+=len(contrast)
            models,prior=fit_models(wide.design(train,late,stages,camera,thin=True),train,stages,contrast)
            weights[name][role]=dict(models={NAMES[a]:v for a,v in models.items()},prior_positions=[r["truth"].tolist() for r in train])
            for r in val:
                x,valid=wide.candidate_features(late[r["i"]],r["pose"],camera,stages)
                local=probes(r,late[r["i"]],camera)
                row=dict(task=task,episode=r["episode"],frame=r["frame"],role=role,motion_m=r["motion_m"],xy=r["truth"][:2].tolist(),
                         errors_cm={},predictions={},close_probe_win={},angles=[] if local is None else local[1].tolist())
                for arm in ARMS:
                    key=NAMES[arm]
                    head=models[arm]
                    p,_,_=wide.decode(wide.logits(x,valid,head,prior),stages)
                    row["predictions"][key]=p.tolist()
                    row["errors_cm"][key]=float(np.linalg.norm(p[:2]-r["truth"][:2])*100)
                    if local is not None:
                        z,d=local
                        row["close_probe_win"][key]=((z[0]-z[1+d])/head["scale"]@head["weights"]>0).tolist()
                outcomes.append(row)
        print("Clean localization precision",task,len(outcomes),flush=True)
    assert coverage["train"]==659 and len(outcomes)==151
    all_stats=tally(outcomes)
    moving=tally([r for r in outcomes if r["motion_m"]>=.01])
    stats=all_stats["metrics"]
    near=stats["near_rank"]
    gates=dict(two_cm_gain=all(near["within_2cm"]-stats[b]["within_2cm"]>=.05 for b in ("location","far_rank")),
               mean_preserved=all(near["mean_cm"]-stats[b]["mean_cm"]<=.10 for b in ("location","far_rank")),
               one_cm_preserved=near["within_1cm"]>=stats["location"]["within_1cm"])
    weights_path=HERE/"precision_weights.json"
    wide.write(weights_path,dict(lock=wide.digest(LOCK),models=weights,plus_training_inputs=0))
    summary=dict(full=all_stats,moved=moving,coverage=dict(coverage),gates=gates,advanced=all(gates.values()),
                job=os.environ["SLURM_JOB_ID"],lock=wide.digest(LOCK),weights=wide.digest(weights_path),
                new_policy_scores=0,protected_cases_read=0,plus_training_inputs=0)
    wide.write(HERE/"precision_verified.json",dict(summary,rows=outcomes))
    print(summary,flush=True)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("mode",choices=("freeze","run"))
    {"freeze":freeze,"run":run}[p.parse_args().mode]()
