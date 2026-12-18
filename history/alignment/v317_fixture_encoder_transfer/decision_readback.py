"""Check whether stage probabilities are useful beyond an inactive gate."""
from pathlib import Path

import numpy as np

from v33.common import now, sha, write
from v182_joint_object_localization.probe import predict,ridge,weight_by_episode
from v227_clean_metric_geometry.depth import read
from v309_clean_fixture_label_pool.labels import slurm
from . import transfer


def run():
    p=transfer.checked()
    gpu=slurm("7231453")
    assert set(gpu)==set(transfer.TASKS)
    published=transfer.BASE/"verified.json"
    out=read(published)
    assert out["fit_clean_only"] and out["new_policy_scores"]==0
    result={}
    for task,job in gpu.items():
        source=transfer.BASE/f"GPU_{job}_t{task}/completed.json"
        assert out["evidence"][str(source)]==sha(source)
        fit=[r for r in read(p["train_features"][str(task)])["rows"] if r["sample"]["split"]=="train"]
        ids=np.array([r["sample"]["episode"] for r in fit])
        time=np.array([r["sample"]["raw_frame"] for r in fit])/520
        baseline=np.c_[time,time**2,time**3,np.asarray([r["proprio"] for r in fit])]
        y=np.array([r["sample"]["post_placement_open"] for r in fit],dtype=float)
        assert len(set(ids))==28
        arms=("proprio_time","memory","dino","inactive")
        models={a:ridge(baseline if a=="proprio_time" else np.c_[baseline,[r[a] for r in fit]],y[:,None],weight_by_episode(ids),.7)
                for a in arms if a!="inactive"}
        rows=[]
        for trial in read(source)["trials"]:
            frames=trial["frames"]
            y=np.asarray([r["truth"][0] for r in frames])
            base=np.asarray([r["base"] for r in frames])
            pred={a:predict(base if a=="proprio_time" else np.c_[base,[r[a] for r in frames]],m)[:,0].clip(0,1)
                  for a,m in models.items()}
            pred["inactive"]=np.zeros(len(y))
            rows.append(dict(case=trial["case_id"],suite=trial["suite"],target=y,forecast=pred))
        suites={}
        for key in ("clean","plus"):
            scope=[r for r in rows if r["suite"]==key]
            y=np.concatenate([r["target"] for r in scope])
            targets=int(y.sum())
            stages={}
            for a in arms:
                est=np.concatenate([r["forecast"][a] for r in scope])
                counts=np.bincount((2*y.astype(int)+(est>=.5).astype(int)),minlength=4)
                tp,fp=int(counts[3]),int(counts[1])
                error=float(np.mean([np.square(r["target"]-r["forecast"][a]).mean() for r in scope]))
                if a!="inactive":
                    recorded=out["results"][str(task)]["Clean" if key=="clean" else "OOD"]["values"][a][0]
                    assert abs(recorded-error)<1e-10
                stages[a]=dict(brier_macro_case=error,true_positives=tp,false_positives=fp,
                    recall=tp/targets if targets else None,precision=tp/(tp+fp) if tp+fp else None)
            suites[key]=dict(cases=len(scope),windows=len(y),positive_windows=targets,models=stages)
        result[str(task)]=suites
    path=transfer.BASE/"decision_readback.json"
    assert not path.exists()
    write(path,dict(utc=now(),source_sha256=sha(published),threshold=.5,fit_clean_only=True,
        no_policy_scores=True,results=result))
    print(result,flush=True)


if __name__=="__main__":
    run()
