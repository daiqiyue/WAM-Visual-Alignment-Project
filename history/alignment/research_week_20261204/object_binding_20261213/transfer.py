"""Leave-one-task-out localization with a shared wrist-relative supervision frame."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import os
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

from binding import HERE, wide

SOURCE=Path("/path/to/reports/cosmos_late_visual_residual_dec07")
LOCK=HERE/"transfer_lock.json"
ARMS=("prior","proprio","world","wrist")


def freeze():
    lock=wide.read(SOURCE/"input_lock.json")
    receipt=wide.read(SOURCE/"extraction_verified.json")
    assert receipt["plan"]==wide.digest(SOURCE/"input_lock.json")
    assert receipt["features"]==wide.digest(SOURCE/"features.npz")
    assert lock["plus_training_inputs"]==0
    sources=(Path(__file__),HERE/"transfer_protocol.md",HERE/"transfer.sh",SOURCE/"input_lock.json",
             SOURCE/"features.npz",SOURCE/"extraction_verified.json",SOURCE/"fit.py",SOURCE/"prepare.py")
    wide.write(LOCK,dict(sources={str(p):wide.digest(p) for p in sources},
                         expected_tasks=sorted({r["task"] for r in lock["cases"]["validation"].values()}),
                         plus_training_inputs=0,protected_cases_read=0))
    print("Locked task-excluded clean coordinate comparison",flush=True)


def mean_prior(rows,vectors):
    groups=defaultdict(list)
    for row,y in zip(rows,vectors,strict=True):
        groups[row["episode"]].append(y)
    return np.mean([np.mean(y,axis=0) for y in groups.values()],axis=0)


def evaluate(rows):
    groups=defaultdict(list)
    for row in rows:
        groups[row["task"],row["episode"]].append(row)
    return dict(episodes=len(groups),rows=len(rows),
                xy_cm={a:float(np.mean([np.mean([r["errors"][a] for r in group]) for group in groups.values()]))
                       for a in ARMS})


def run():
    assert os.environ.get("SLURM_JOB_ID")
    # The archived ridge implementation fixes the 0.20 penalty and episode weights.
    sys.path.insert(0,str(SOURCE))
    import fit as ridge

    proof=wide.read(LOCK)
    assert all(wide.digest(p)==h for p,h in proof["sources"].items())
    raw=wide.read(SOURCE/"input_lock.json")
    train,validate=[[dict(row,key=key) for key,row in raw["cases"][split].items()] for split in ("train","validation")]
    assert len(train)==790 and len(validate)==165
    assert not ({r["episode"] for r in train}&{r["episode"] for r in validate})
    rows=train+validate
    phase=np.asarray([r["lead"]/16 for r in rows])
    pose=np.asarray([r["hand"] for r in rows])
    offset=np.asarray([r["local"] for r in rows])
    xyz=np.asarray([r["xyz"] for r in rows])
    rotation=Rotation.from_rotvec(pose[:,3:6]).as_matrix()
    np.testing.assert_allclose(xyz,pose[:,:3]+np.einsum("nij,nj->ni",rotation,offset),rtol=0,atol=2e-6)
    proprio=np.c_[pose[:,:3],rotation[:,:,:2].reshape(len(rows),-1),pose[:,6:],phase]
    with np.load(SOURCE/"features.npz",allow_pickle=False) as f:
        camera=np.array([f[r["key"]][0] for r in rows],dtype=np.float64)
    appearance=np.c_[proprio,camera]
    target_name=np.asarray([r["goal"][1] for r in rows])
    tasks=np.asarray([r["task"] for r in rows])
    outcomes=[]
    all_models={}
    for task in proof["expected_tasks"]:
        inclusion=(tasks[:len(train)]!=task)
        keep=np.flatnonzero(inclusion)
        test=np.flatnonzero(tasks[len(train):]==task)+len(train)
        assert len(test) and not set(tasks[keep])&set(tasks[test])
        source_rows=[rows[j] for j in keep]
        global_mean=mean_prior(source_rows,offset[keep])
        templates={}
        for name in sorted(set(target_name[keep])):
            subset=keep[target_name[keep]==name]
            if len({rows[j]["episode"] for j in subset})>=5:
                templates[name]=mean_prior([rows[j] for j in subset],offset[subset])
        local=np.stack([templates.get(name,global_mean) for name in target_name])
        prior=pose[:,:3]+np.einsum("nij,nj->ni",rotation,local)
        residual=offset-local
        weight=ridge.weights(source_rows)
        models=dict(proprio=ridge.fit(proprio[keep],residual[keep],weight),
                    wrist=ridge.fit(appearance[keep],residual[keep],weight),
                    world=ridge.fit(appearance[keep],xyz[keep]-prior[keep],weight))
        predictions=dict(prior=prior[test],world=prior[test]+ridge.predict(models["world"],appearance[test]))
        for arm,features in (("proprio",proprio),("wrist",appearance)):
            predictions[arm]=prior[test]+np.einsum("nij,nj->ni",rotation[test],ridge.predict(models[arm],features[test]))
        for i,j in enumerate(test):
            r=rows[j]
            outcomes.append(dict(task=task,episode=r["episode"],lead=r["lead"],role=str(target_name[j]),
                                 source_role_present=target_name[j] in templates,true_xyz=xyz[j].tolist(),
                                 predictions={a:p[i].tolist() for a,p in predictions.items()},
                                 errors={a:float(np.linalg.norm(p[i,:2]-xyz[j,:2])*100) for a,p in predictions.items()}))
        all_models[str(task)]=dict(source_tasks=sorted(map(int,set(tasks[keep]))),source_episodes=len({r["episode"] for r in source_rows}),
                                  fitted=models,role_prior={k:v.tolist() for k,v in templates.items()},global_prior=global_mean.tolist())
        print("Clean task-excluded fold",task,len(test),flush=True)
    assert len(outcomes)==165 and len({r["episode"] for r in outcomes})==46
    by_lead={str(k):evaluate([r for r in outcomes if r["lead"]==k]) for k in (16,8,0)}
    main=[r for r in outcomes if r["lead"]==8]
    by_task=defaultdict(lambda:defaultdict(list))
    for r in main:
        by_task[r["task"]][r["episode"]].append(r["errors"]["world"]-r["errors"]["wrist"])
    units=np.array([(sum(np.mean(values) for values in v.values()),len(v)) for v in by_task.values()])
    rng=np.random.default_rng(20261213)
    sample=units[rng.integers(0,len(units),size=(5000,len(units)))].sum(axis=1)
    ci=np.quantile(sample[:,0]/sample[:,1],[.025,.975]).tolist()
    critical=by_lead["8"]["xy_cm"]
    gate=(critical["world"]-critical["wrist"]>=.10 and critical["proprio"]-critical["wrist"]>=.10 and ci[0]>0)
    w=HERE/"transfer_weights.json"
    wide.write(w,dict(lock=wide.digest(LOCK),models=all_models,plus_training_inputs=0))
    summary=dict(by_lead=by_lead,shared_role=evaluate([r for r in main if r["source_role_present"]]),
                 absent_role=evaluate([r for r in main if not r["source_role_present"]]),task_paired_interval_cm=ci,
                 advanced=bool(gate),plus_training_inputs=0,protected_cases_read=0,new_policy_scores=0,
                 lock=wide.digest(LOCK),weights=wide.digest(w),job=os.environ["SLURM_JOB_ID"])
    wide.write(HERE/"transfer_verified.json",dict(summary,rows=outcomes))
    print(summary,flush=True)


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("mode",choices=("freeze","run"))
    {"freeze":freeze,"run":run}[parser.parse_args().mode]()
