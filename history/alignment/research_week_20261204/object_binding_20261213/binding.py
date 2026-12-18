"""Same-frame object identity contrast for clean location supervision."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import importlib.util
import json
import os
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logsumexp, softmax

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
PARENT=HERE.with_name("wide_clean_relocalization_20261207")
SPEC=importlib.util.spec_from_file_location("wide_location_fit",PARENT/"fit.py")
wide=importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(wide)
LOCK=HERE/"lock.json"
ARMS=("location","empty_rank","object_rank")
RANK_WEIGHT=.25
MIN_SEPARATION=.04


def freeze():
    source=wide.read(PARENT/"lock.json")
    parent=wide.read(PARENT/"verified.json")
    assert parent["lock"]==wide.digest(PARENT/"lock.json")
    assert source["plus_training_inputs"]==source["protected_cases_read"]==0
    assert parent["new_policy_scores"]==0
    provenance=dict(source["sources"])
    for path in (Path(__file__),HERE/"protocol.md",HERE/"run.sh",PARENT/"fit.py",PARENT/"lock.json",
                 PARENT/"verified.json"):
        provenance[str(path)]=wide.digest(path)
    assert all(wide.digest(p)==h for p,h in provenance.items())
    wide.write(LOCK,dict(inputs=provenance,clean_plan=str(PARENT/"lock.json"),rank_weight=RANK_WEIGHT,
                         min_separation=MIN_SEPARATION,plus_training_inputs=0,protected_cases_read=0))
    print("Locked clean object binding data and matched objectives.",flush=True)


def visibility(points,pose,cameras):
    from research_week_20261204.local_grasp_likelihood.geometry import project

    return np.asarray([project(points,pose,cameras,name)[1] for name in ("external","wrist")]).T


def probe_pair(grid,pose,cameras,target,other):
    delta=other-target
    if np.linalg.norm(delta[:2])<MIN_SEPARATION:
        return None
    angles=np.deg2rad(np.array([180,150,210,120,240,90,270,60,300,30,330]))
    x=delta[0]*np.cos(angles)-delta[1]*np.sin(angles)
    y=delta[0]*np.sin(angles)+delta[1]*np.cos(angles)
    probes=target+np.column_stack([x,y,np.full(len(x),delta[2])])
    points=np.vstack([target,other,probes])
    available=visibility(points,pose,cameras)
    if not (available[:2].any(axis=1).all() and (available[0]&available[1]).any()):
        return None
    valid=np.all(available[2:]==available[1],axis=1)&(np.linalg.norm(probes[:,:2]-other[:2],axis=1)>=MIN_SEPARATION-1e-10)
    such=np.flatnonzero(valid)
    if not len(such):
        return None
    use=points[[0,1,2+such[0]]]
    feature,mask=wide.candidate_features(grid,pose,cameras,use)
    assert mask.all() and np.isfinite(feature).all()
    np.testing.assert_allclose(np.linalg.norm(use[1]-target),np.linalg.norm(use[2]-target),rtol=0,atol=1e-10)
    return dict(x=feature.astype(float),points=use)


def role_pairs(rows,late_rows,grids,cameras):
    out={}
    for j,row in enumerate(rows):
        actual=late_rows[row["i"]]["targets"]
        target=np.asarray(actual[row["role"]])
        for other in sorted(set(actual)-{row["role"]}):
            result=probe_pair(grids[row["i"]],row["pose"],cameras,target,np.asarray(actual[other]))
            if result is not None:
                assert j not in out
                out[j]=dict(other=other,**result)
    return out


def fit_models(arrays,train,points,pairs):
    x,visible,distance,ids=arrays
    true=np.asarray([r["truth"] for r in train])
    prior=wide.kernel_prior(points,true)
    labels=softmax(np.where(visible,-.5*distance**2,-1e6),axis=1)
    offset=np.where(visible,np.log(prior[ids]),-1e6)
    centered=x.astype(float)-x.mean(axis=1,keepdims=True,dtype=float)
    scale=np.maximum(np.sqrt(np.mean(centered**2,axis=(0,1))),1e-5)
    design=centered/scale
    weights=wide.strata_weights(train)
    diffs={}
    if pairs:
        row_counts=Counter(train[j]["episode"] for j in pairs)
        equal_episode=np.array([1./row_counts[train[j]["episode"]] for j in pairs])
        pw=equal_episode/equal_episode.sum()
        feats=np.stack([v["x"] for v in pairs.values()])
        diffs={"object_rank":(feats[:,0]-feats[:,1])/scale,"empty_rank":(feats[:,0]-feats[:,2])/scale}

    def objective(w,contrast):
        s=design@w+offset
        errors=(softmax(s,axis=1)-labels)*weights[:,None]
        loss=float(weights@(logsumexp(s,axis=1)-(labels*s).sum(1))+.015*(w@w))
        grad=np.einsum("nk,nkd->d",errors,design)+.03*w
        if contrast is not None:
            m=contrast@w
            loss+=RANK_WEIGHT*float(pw@np.logaddexp(0,-m))
            grad-=RANK_WEIGHT*((pw*expit(-m))@contrast)
        return loss,grad

    result={}
    base=np.zeros(x.shape[-1])
    for arm in ARMS:
        if not diffs and arm!="location":
            result[arm]=result["location"]
            continue
        found=minimize(objective,base,args=(diffs.get(arm),),method="L-BFGS-B",jac=True,
                       options={"ftol":1e-13,"gtol":1e-8,"maxiter":700})
        assert found.success and np.max(np.abs(found.jac))<2e-5,(found.message,arm)
        result[arm]=dict(weights=found.x.tolist(),scale=scale.tolist())
        if arm=="location":
            base=found.x
    return result,prior


def stats(rows,keys):
    by_episode=defaultdict(list)
    for r in rows:
        by_episode[r["episode"]].append(r)
    output=dict(rows=len(rows),episodes=len(by_episode),tasks=sorted({r["task"] for r in rows}))
    for key in keys:
        output[key]={arm:float(np.mean([np.mean([r[key][arm] for r in rs]) for rs in by_episode.values()]))
                     for arm in ARMS}
    return output


def interval(rows,arm,metric):
    groups=defaultdict(list)
    for r in rows:
        groups[r["task"],r["episode"]].append(float(r[metric]["object_rank"])-float(r[metric][arm]))
    by_task=defaultdict(list)
    for (task,e), values in groups.items():
        by_task[task].append(np.mean(values))
    units=np.asarray([(sum(vals),len(vals)) for vals in by_task.values()])
    rng=np.random.default_rng(20261213)
    samples=units[rng.integers(0,len(units),size=(4000,len(units)))].sum(axis=1)
    return np.quantile(samples[:,0]/samples[:,1],[.025,.975]).tolist()


def run():
    assert os.environ.get("SLURM_JOB_ID"),"Fit is executed on an allocated PACE CPU node."
    lock=wide.read(LOCK)
    assert lock["plus_training_inputs"]==lock["protected_cases_read"]==0 and lock["rank_weight"]==RANK_WEIGHT
    assert all(wide.digest(p)==h for p,h in lock["inputs"].items())
    cohort=wide.read(lock["clean_plan"])
    scene=wide.read(wide.SCENE)
    split=wide.read(wide.SPLIT)["episodes"]
    tasks={r["task_index"]:r["instruction"] for r in split if r["split"]=="train"}
    calibration=wide.read(wide.CAMERAS)["camera_calibration"]
    trained,observations,counts={},[],{}
    train_episodes=set()
    train_rows=0
    for task in range(10):
        key=str(task)
        p,q=(Path(cohort[s][key]) for s in ("early","late"))
        with np.load(p.with_name("grids.npz"),allow_pickle=False) as f:
            early=f["grids"]
        with np.load(q.with_name("grids.npz"),allow_pickle=False) as f:
            late=f["grids"]
        late_rows=wide.read(q.with_name("rows.json"))
        camera=calibration[tasks[task]]["geometry"]
        items,_=wide.join(task,wide.read(p.with_name("rows.json")),late_rows,scene[key],camera,early)
        bounds=cohort["bounds"][key]
        points=wide.lattice(np.asarray(bounds["low"]),np.asarray(bounds["high"]))
        trained[key],counts[key]={},{"train_pairs":0,"val_pairs":0}
        for role,all_rows in items.items():
            train=[r for r in all_rows if r["split"]=="train"]
            val=[r for r in all_rows if r["split"]=="validation"]
            train_episodes.update(r["episode"] for r in train)
            train_rows+=len(train)
            assert not ({r["episode"] for r in train}&{r["episode"] for r in val})
            paired=role_pairs(train,late_rows,late,camera)
            compare=role_pairs(val,late_rows,late,camera)
            counts[key]["train_pairs"]+=len(paired)
            counts[key]["val_pairs"]+=len(compare)
            models,prior=fit_models(wide.design(train,late,points,camera,thin=True),train,points,paired)
            trained[key][role]=dict(models=models,prior_positions=[r["truth"].tolist() for r in train],
                                    train_pairs=len(paired),val_pairs=len(compare))
            for j,row in enumerate(val):
                x,mask=wide.candidate_features(late[row["i"]],row["pose"],camera,points)
                pair=compare.get(j)
                rec=dict(task=task,episode=row["episode"],frame=row["frame"],role=role,xy=row["truth"][:2].tolist(),
                         natural_motion_m=row["motion_m"],paired=pair is not None,errors_cm={},predictions={})
                if pair:
                    rec.update(distractor=pair["other"],candidate_locations=pair["points"].tolist(),
                               margin={},visual_choice={},with_prior_choice={},wrong_object={})
                for arm in ARMS:
                    head=models[arm]
                    point, _, _=wide.decode(wide.logits(x,mask,head,prior),points)
                    error=float(np.linalg.norm(point[:2]-row["truth"][:2])*100)
                    rec["errors_cm"][arm]=error
                    rec["predictions"][arm]=point.tolist()
                    if pair:
                        d=(pair["x"][0]-pair["x"][1])/head["scale"]
                        margin=float(d@head["weights"])
                        coords=pair["points"][:2]
                        nearest=np.linalg.norm(points[None]-coords[:,None],axis=2).argmin(axis=1)
                        own_prior=prior[nearest]
                        rec["margin"][arm]=margin
                        rec["visual_choice"][arm]=int(margin>0)
                        rec["with_prior_choice"][arm]=int(margin+np.log(own_prior[0]/own_prior[1])>0)
                        rec["wrong_object"][arm]=int(np.linalg.norm(point[:2]-coords[1,:2])*100<error)
                observations.append(rec)
        print("Fitted role-specific clean binding",task,counts[key],flush=True)
    assert train_rows==659 and len(train_episodes)==308 and len(observations)==151
    paired=[r for r in observations if r["paired"]]
    assert len({r["task"] for r in paired})>=4
    m=stats(paired,("visual_choice","with_prior_choice","wrong_object"))
    loc=stats(observations,("errors_cm",))
    moving=stats([r for r in observations if r["natural_motion_m"]>=.01],("errors_cm",))
    exams=dict(visual_margin=all(m["visual_choice"]["object_rank"]-m["visual_choice"][arm]>=.05
                                 for arm in ARMS[:2]),
               no_extra_wrong_object=all(m["wrong_object"]["object_rank"]<=m["wrong_object"][arm]
                                         for arm in ARMS[:2]),
               location_preserved=loc["errors_cm"]["object_rank"]<=loc["errors_cm"]["location"]+.15)
    path=HERE/"weights.json"
    wide.write(path,dict(lock=wide.digest(LOCK),models=trained,plus_training_inputs=0))
    summary=dict(pairs=m,location=loc,moving=moving,coverage=counts,gates=exams,advanced=all(exams.values()),
                 task_interval={arm:interval(paired,arm,"visual_choice") for arm in ARMS[:2]},
                 train_episodes=len(train_episodes),train_rows=train_rows,lock=wide.digest(LOCK),
                 checkpoint=wide.digest(path),job=os.environ["SLURM_JOB_ID"],plus_training_inputs=0,
                 protected_cases_read=0,new_policy_scores=0)
    wide.write(HERE/"verified.json",dict(summary,rows=observations))
    print(json.dumps(summary,indent=2),flush=True)


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("mode",choices=("freeze","run"))
    {"freeze":freeze,"run":run}[cli.parse_args().mode]()
