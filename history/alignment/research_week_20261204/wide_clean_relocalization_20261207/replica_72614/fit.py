"""Fit wide target search on original clean observations and two frozen cameras."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit,logsumexp,softmax

HERE=Path(__file__).resolve().parent
ROOT=Path("/path/to/Conv_AI")
PROJECT=ROOT/"alignment/research_week_20261204"
PREVIOUS=Path("/path/to/reports/cosmos_clean_motion_trust_dec07")
SCENE=PROJECT/"scene_visual/GPU_7557977/models.json"
CAMERAS=ROOT/"alignment/v142_projected_grasp/completed.json"
SPLIT=ROOT/"dataset_split_v3.json"
LOCK=HERE/"lock.json"
MOVE=.01
STEP=np.array([.02,.02,.04])
MARGIN=np.array([.08,.08,.06])
BANDWIDTH=np.array([.018,.018,.025])
ARMS=("first","legacy_current","narrow_fit","wide_frozen","wide_fit","fixed_blend","adaptive")


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda:f.read(2**20),b""):
            h.update(block)
    return h.hexdigest()


def write(path,value):
    with Path(path).open("x") as f:
        json.dump(value,f,indent=2,allow_nan=False)
        f.write("\n")


def lattice(low,high):
    lower=np.floor((low-MARGIN+1e-10)/STEP).astype(int)
    upper=np.ceil((high+MARGIN-1e-10)/STEP).astype(int)
    axes=[np.arange(a,b+1)*h for a,b,h in zip(lower,upper,STEP,strict=True)]
    return np.stack(np.meshgrid(*axes,indexing="ij"),axis=-1).reshape(-1,3)


def freeze():
    parent=read(PREVIOUS/"lock.json")
    previous=read(PREVIOUS/"verified.json")
    assert previous["lock"]==digest(PREVIOUS/"lock.json")
    assert previous["plus_training_inputs"]==previous["protected_cases_read"]==previous["policy_rollouts"]==0
    assert all(digest(p)==h for p,h in parent["source"].items())
    files=[Path(__file__),HERE/"protocol.md",HERE/"run.sh",PREVIOUS/"lock.json",PREVIOUS/"verified.json",
           SCENE,CAMERAS,SPLIT,PROJECT/"local_grasp_likelihood/geometry.py",PROJECT/"scene_visual/vision.py"]
    scene=read(SCENE)
    bounds={}
    for task in range(10):
        key=str(task)
        by_name={m["name"] for m in scene[key] if not m["fixed"]}
        early,later=(Path(parent[n][key]) for n in ("early","late"))
        observations=[]
        for p,is_early in ((early,True),(later,False)):
            files.extend([p,p.with_name("rows.json"),p.with_name("grids.npz")])
            for r in read(p.with_name("rows.json")):
                if r["split"]!="train":
                    continue
                positions=(r["first"] if is_early else r)["targets"]
                observations.extend(v for k,v in positions.items() if k in by_name)
        observations=np.asarray(observations)
        support=np.concatenate([np.asarray(m["points"]) for m in scene[key] if not m["fixed"]])
        low=np.minimum(support.min(0),observations.min(0))
        high=np.maximum(support.max(0),observations.max(0))
        candidates=lattice(low,high)
        assert 81<len(candidates)<10000
        bounds[key]=dict(low=low.tolist(),high=high.tolist(),points=len(candidates))
    write(LOCK,dict(sources={str(p):digest(p) for p in files},early=parent["early"],late=parent["late"],
                    bounds=bounds,training_only_bounds=True,plus_training_inputs=0,protected_cases_read=0))
    print("Frozen clean-only 3D envelopes", {k:v["points"] for k,v in bounds.items()},flush=True)


def kernel_prior(points,y):
    scale=np.array([.055,.055,.055])
    d=(points[None]-y[:,None])/scale
    prior=np.exp(-.5*np.sum(d*d,axis=2)).mean(axis=0)
    return prior/prior.max()+.035


def strata_weights(rows):
    stationary=np.asarray([r["motion_m"]<MOVE for r in rows])
    episodes=np.asarray([r["episode"] for r in rows])
    weight=np.zeros(len(rows))
    for mark in set(stationary):
        group=stationary==mark
        seen=Counter(episodes[group])
        base=np.asarray([1./seen[e] for e in episodes[group]])
        weight[group]=base/base.sum()/len(set(stationary))
    return weight


def candidate_features(grids,pose,camera,points):
    from research_week_20261204.local_grasp_likelihood.geometry import project,sample_grid

    pieces=[]
    seen=[]
    for i,name in enumerate(("external","wrist")):
        uv,ok=project(points,pose,camera,name)
        pieces.append(sample_grid(grids[i],uv,ok))
        seen.append(ok)
    return np.column_stack(pieces).astype(np.float32),np.any(seen,axis=0)


def design(rows,bank,points,camera,thin=False):
    collected=[]
    rng=np.random.default_rng(72614)
    for r in rows:
        x,seen=candidate_features(bank[r["i"]],r["pose"],camera,points)
        assert seen.any()
        distance=np.linalg.norm((points-r["truth"])/BANDWIDTH,axis=1)
        if thin:
            visible=np.flatnonzero(seen)
            rank=visible[np.argsort(distance[visible],kind="stable")]
            positives=rank[:24]
            pool=rank[24:]
            negative=rng.choice(pool,min(176,len(pool)),replace=False)
            chosen=np.r_[positives,negative]
            if len(chosen)<200:
                hidden=np.flatnonzero(~seen)
                chosen=np.r_[chosen,rng.choice(hidden,200-len(chosen),replace=False)]
        else:
            chosen=np.arange(len(points))
        collected.append((x[chosen],seen[chosen],distance[chosen],chosen))
    return [np.stack(a) for a in zip(*collected,strict=True)]


def fit(arrays,truth,points,weights):
    x,seen,d,ids=arrays
    labels=softmax(np.where(seen,-.5*d*d,-1e6),axis=1)
    prior=kernel_prior(points,truth)
    offset=np.where(seen,np.log(prior[ids]),-1e6)
    x=x.astype(float)-x.mean(axis=1,keepdims=True,dtype=float)
    norm=np.maximum(np.sqrt(np.mean(x*x,axis=(0,1))),1e-5)
    z=x/norm
    def objective(w):
        s=z@w+offset
        error=(softmax(s,axis=1)-labels)*weights[:,None]
        return (float(weights@(logsumexp(s,axis=1)-(labels*s).sum(1))+.015*(w@w)),
                np.einsum("nk,nkd->d",error,z)+.03*w)
    answer=minimize(objective,np.zeros(x.shape[-1]),method="L-BFGS-B",jac=True,
                    options={"ftol":1e-13,"gtol":1e-8,"maxiter":600})
    gradient=float(np.max(np.abs(answer.jac)))
    assert answer.success and gradient<2e-5, (answer.message, gradient)
    return dict(scale=norm.tolist(),weights=answer.x.tolist(),prior=prior.tolist())


def logits(features,visible,head,prior):
    return np.where(visible,(features/head["scale"])@head["weights"]+np.log(prior),-1e6)


def decode(scores,points):
    order=np.argsort(-scores,kind="stable")
    peak=points[order[0]]
    delta=np.abs(points-peak)
    local=(np.linalg.norm(delta[:,:2],axis=1)<=.04)&(delta[:,2]<=.041)
    p=softmax(scores)
    estimate=(p[local]@points[local])/p[local].sum()
    peaks=[]
    for t in order:
        if scores[t]<-10000:
            break
        if all(np.linalg.norm(points[t,:2]-q[:2])>=.045 for q in peaks):
            peaks.append(points[t])
            if len(peaks)==3:
                break
    return estimate,float(p[local].sum()),peaks


def infer(model,raw,valid,points,anchor):
    score=logits(raw,valid,model,np.asarray(model["prior"]))
    pos,mass,peaks=decode(score,points)
    d=np.linalg.norm((points[:,:2]-anchor[:2]),axis=1)
    local=valid&(d<=.04)
    contrast=float(score.max()-score[local].max()) if local.any() else 15.
    features=np.array([100*np.linalg.norm(pos[:2]-anchor[:2]),mass,min(contrast,15.)])
    return pos,features,peaks


def fold_of(ep):
    return int.from_bytes(hashlib.sha256(str(ep).encode()).digest()[:4],"big")%2


def join(task,first_rows,late_rows,original,cal,first_bank):
    from research_week_20261204.local_grasp_likelihood.geometry import predict

    scene={r["name"]:r for r in original if not r["fixed"]}
    anchors={}
    for r in first_rows:
        e=r["episode"]
        now=(r["first"],r["first_grid"])
        if e in anchors:
            assert now==anchors[e]
        anchors[e]=now
    role=defaultdict(list)
    missing=[]
    memo={}
    for i,r in enumerate(late_rows):
        e=r["episode"]
        for name,xyz in r["targets"].items():
            if e not in anchors or name not in anchors[e][0]["targets"]:
                missing.append(dict(task=task,episode=e,split=r["split"],role=name,frame=r["frame"]))
                continue
            first,k=anchors[e]
            if (e,name) not in memo:
                m=scene[name]
                grid=np.asarray(m["points"])
                f,valid=candidate_features(first_bank[k],np.asarray(first["pose"]),cal,grid)
                # Reproduce the archived additive head, including zero inputs for off-camera points.
                memo[e,name]=predict(f.astype(float),np.asarray(m["prior"]),m["dino"])@grid
            anchor=memo[e,name]
            target=np.asarray(xyz)
            motion=np.linalg.norm(target[:2]-np.asarray(first["targets"][name])[:2])
            role[name].append(dict(task=task,episode=e,split=r["split"],role=name,frame=r["frame"],
                                   stage=r["stage"],i=i,anchor=anchor,truth=target,
                                   motion_m=float(motion),pose=np.asarray(r["pose"]),
                                   rgb=r["observation_sha256"]))
    return role,missing


def select_samples(arrays,ix):
    return [a[ix] for a in arrays]


def head_from(arrays,selected,points):
    return fit(arrays,np.asarray([r["truth"] for r in selected]),points,strata_weights(selected))


def task_fit(task,lock,scene,cameras):
    from research_week_20261204.local_grasp_likelihood.geometry import predict

    p,q=[Path(lock[name][str(task)]) for name in ("early","late")]
    with np.load(p.with_name("grids.npz"),allow_pickle=False) as f:
        first=f["grids"]
    with np.load(q.with_name("grids.npz"),allow_pickle=False) as f:
        later=f["grids"]
    grouped,missing=join(task,read(p.with_name("rows.json")),read(q.with_name("rows.json")),scene,cameras,first)
    bounds=lock["bounds"][str(task)]
    broad=lattice(np.asarray(bounds["low"]),np.asarray(bounds["high"]))
    assert len(broad)==bounds["points"]
    models,train_results,val_results={},[],[]
    for m in scene:
        role=m["name"]
        if role not in grouped:
            continue
        rows=grouped[role]
        train=[r for r in rows if r["split"]=="train"]
        val=[r for r in rows if r["split"]=="validation"]
        assert len(train)>=6
        narrow=np.asarray(m["points"])
        nx=design(train,later,narrow,cameras)
        wx=design(train,later,broad,cameras,thin=True)
        small=head_from(nx,train,narrow)
        large=head_from(wx,train,broad)
        # Recreate the wide prior analytically from the original training positions
        # and task envelope instead of storing a duplicate 3D array for every role.
        models[role]=dict(narrow=small,wide={k:v for k,v in large.items() if k!="prior"},
                          wide_prior_positions=[r["truth"].tolist() for r in train])
        for fold in (0,1):
            own=np.asarray([fold_of(r["episode"])==fold for r in train])
            if not own.any():
                continue
            other=~own
            assert other.any() and not set(np.flatnonzero(own))&set(np.flatnonzero(other))
            fold_head=head_from(select_samples(wx,other),[r for i,r in enumerate(train) if other[i]],broad)
            for i in np.flatnonzero(own):
                r=train[i]
                raw,valid=candidate_features(later[r["i"]],r["pose"],cameras,broad)
                pred,conf,_=infer(fold_head,raw,valid,broad,r["anchor"])
                train_results.append(dict(r,current=pred,confidence=conf))
        for r in val:
            a=r["anchor"]
            x,v=candidate_features(later[r["i"]],r["pose"],cameras,narrow)
            w,z=candidate_features(later[r["i"]],r["pose"],cameras,broad)
            old=predict(x.astype(float),np.asarray(m["prior"]),m["dino"])@narrow
            nf,_,_=infer(small,x,v,narrow,a)
            wide0,_,_=decode(logits(w,z,m["dino"],np.asarray(large["prior"])),broad)
            wide,conf,top=infer(large,w,z,broad,a)
            y=r["truth"]
            def floor(ps):
                return float(100*np.linalg.norm(y[:2]-np.clip(y[:2],ps[:,:2].min(0),ps[:,:2].max(0))))
            pred=dict(first=a.tolist(),legacy_current=old.tolist(),narrow_fit=nf.tolist(),
                      wide_frozen=wide0.tolist(),wide_fit=wide.tolist())
            val_results.append(dict({k:r[k] for k in ("task","episode","frame","role","stage","motion_m","rgb")},
                    target=y.tolist(),positions=pred,confidence=conf.tolist(),narrow_floor_cm=floor(narrow),
                    wide_floor_cm=floor(broad),nearest_visible_wide_cm=float(100*np.linalg.norm(broad[z]-y,axis=1).min()),
                    top_wide_xy_cm=[float(100*np.linalg.norm(y[:2]-pt[:2])) for pt in top]))
    return models,train_results,val_results,missing


def fit_blends(rows):
    weight=strata_weights(rows)
    a,b,y=(np.asarray([r[k][:2] for r in rows])*100 for k in ("anchor","current","truth"))
    delta=b-a
    dot=np.sum((y-a)*delta,axis=1)
    fraction=float(np.clip((weight@dot)/(weight@np.sum(delta**2,axis=1)),0,1))
    x=np.asarray([r["confidence"] for r in rows])
    mu=x.mean(0)
    sig=np.maximum(x.std(0),1e-6)
    design=np.column_stack([np.ones(len(x)),(x-mu)/sig])
    def objective(w):
        p=expit(design@w)
        error=a+p[:,None]*delta-y
        value=np.sum(weight*np.sum(error**2,axis=1))+.08*np.sum(w[1:]**2)
        g=design.T@(2*weight*p*(1-p)*np.sum(error*delta,axis=1))
        g[1:]+=.16*w[1:]
        return value,g
    out=minimize(objective,np.zeros(4),jac=True,method="L-BFGS-B",bounds=[(-8,8)]*4)
    assert out.success,out.message
    return dict(fixed=fraction,coef=out.x.tolist(),mean=mu.tolist(),scale=sig.tolist())


def metrics(rows):
    grouped=defaultdict(list)
    for r in rows:
        grouped[r["episode"]].append(r)
    assert grouped
    return dict(rows=len(rows),episodes=len(grouped),
                error_cm={m:float(np.mean([np.mean([r["error_cm"][m] for r in values])
                                            for values in grouped.values()])) for m in ARMS},
                within_3cm={m:sum(r["error_cm"][m]<=3 for r in rows) for m in ARMS},
                top3_within_3cm=sum(min(r["top_wide_xy_cm"])<=3 for r in rows),
                geometric_floor_cm={m:float(np.mean([np.mean([r[m+"_floor_cm"] for r in values])
                             for values in grouped.values()])) for m in ("narrow","wide")})


def run():
    assert os.environ.get("SLURM_JOB_ID")
    s=read(LOCK)
    assert all(digest(p)==v for p,v in s["sources"].items())
    assert s["plus_training_inputs"]==s["protected_cases_read"]==0 and s["training_only_bounds"]
    scene=read(SCENE)
    info=read(CAMERAS)["camera_calibration"]
    instructions={r["task_index"]:r["instruction"] for r in read(SPLIT)["episodes"] if r["split"]=="train"}
    train,validation,excluded=[],[],[]
    heads={}
    for task in range(10):
        h,t,v,e=task_fit(task,s,scene[str(task)],info[instructions[task]]["geometry"])
        heads[str(task)]=h
        train.extend(t);validation.extend(v);excluded.extend(e)
        print("Clean task",task,len(t),len(v),flush=True)
    assert len(train)==659 and len(validation)==151 and len({r["episode"] for r in validation})==69
    assert not ({r["episode"] for r in train}&{r["episode"] for r in validation})
    blends=fit_blends(train)
    for r in validation:
        a=np.asarray(r["positions"]["first"])
        b=np.asarray(r["positions"]["wide_fit"])
        x=np.asarray(r["confidence"])
        alpha=float(expit(np.r_[1,(x-blends["mean"])/blends["scale"]]@np.asarray(blends["coef"])))
        r["positions"]["fixed_blend"]=(a+blends["fixed"]*(b-a)).tolist()
        r["positions"]["adaptive"]=(a+alpha*(b-a)).tolist()
        r["fraction"]=alpha
        r["error_cm"]={k:float(100*np.linalg.norm(np.asarray(v)[:2]-r["target"][:2]))
                       for k,v in r["positions"].items()}
    moved=[r for r in validation if r["motion_m"]>=MOVE]
    still=[r for r in validation if r["motion_m"]<MOVE]
    outside=[r for r in moved if r["narrow_floor_cm"]>0]
    assert len(moved)==15 and len(outside)==6
    scores=dict(moved=metrics(moved),stationary=metrics(still),outside_old=metrics(outside),all=metrics(validation))
    mm=scores["moved"]["error_cm"]
    ss=scores["stationary"]["error_cm"]
    gates=dict(moved_gain=all(mm[c]-mm["adaptive"]>=.5 for c in ("first","narrow_fit")),
               stationary_preserved=ss["adaptive"]<=ss["first"]+.15,
               two_outside_relocated=scores["outside_old"]["within_3cm"]["adaptive"]>=2)
    ckpt=HERE/"weights.json"
    write(ckpt,dict(lock=digest(LOCK),bounds=s["bounds"],heads=heads,blends=blends,plus_training_inputs=0))
    result=dict(scores=scores,gates=gates,advanced=all(gates.values()),train_rows=len(train),validation_rows=len(validation),
                model=digest(ckpt),lock=digest(LOCK),new_policy_scores=0,plus_training_inputs=0,
                protected_cases_read=0,job=os.environ["SLURM_JOB_ID"])
    write(HERE/"verified.json",dict(result,rows=validation,excluded=excluded))
    print(json.dumps(result,indent=2),flush=True)


def fixture():
    low=np.array([-.04,-.02,.44])
    high=np.array([.06,.02,.44])
    g=lattice(low,high)
    assert np.all(g.min(0)<low) and np.all(g.max(0)>high)
    good=np.argmax(g[:,0])
    score=np.zeros(len(g))
    score[good]=30
    p,mass,modes=decode(score,g)
    assert np.linalg.norm(g[good]-p)<1e-8 and mass>.99 and len(modes)==3
    assert np.isfinite(kernel_prior(g,np.asarray([g[good]]))).all()
    print("Wide lattice coverage, peaked posterior decoding and training prior checks passed",flush=True)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("fixture","freeze","run"))
    {"fixture":fixture,"freeze":freeze,"run":run}[p.parse_args().mode]()
