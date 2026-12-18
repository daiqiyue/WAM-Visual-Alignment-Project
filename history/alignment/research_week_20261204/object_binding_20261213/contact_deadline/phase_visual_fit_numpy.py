"""Compare matched visual heads on independent original clean demonstrations."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
import os
from pathlib import Path
from time import monotonic

import numpy as np

from phase_visual_raw import LOCK
from continue_native import HERE, filehash, read, write

ARMS=("pose","visual","world_location","relative_location")
SEEDS=(7,11,17)
STEPS=700
BATCH=128


def data(features):
    lock=read(LOCK)
    receipt=read(features/"verified.json")
    assert receipt["lock"]==filehash(LOCK) and receipt["plus_inputs"]==receipt["protected_cases_read"]==0
    assert all(filehash(p)==h for p,h in receipt["sources"].items())
    rows=[]
    vectors=[]
    for task in range(10):
        evidence=HERE/f"phase_raw_{receipt['label_job']}_{task}.json"
        assert filehash(evidence)==receipt["sources"][str(evidence)]
        labels=read(evidence)
        assert labels["task"]==task and labels["lock"]==filehash(LOCK)
        path=features/f"task_{task}.npz"
        assert filehash(path)==receipt["sources"][str(path)]
        visual={}
        with np.load(path,allow_pickle=False) as bank:
            episodes={r["episode"] for r in labels["rows"]}
            for e in episodes:
                assert lock["cases"][str(e)]["task"]==task
                indices=bank[f"e{e}_frames"]
                values=bank[f"e{e}_vision"].astype(np.float32)
                assert values.shape==(len(indices),1024) and np.isfinite(values).all()
                visual.update({(e,t):p for t,p in zip(indices,values,strict=True)})
        for row in labels["rows"]:
            vectors.append(visual[row["episode"],row["frame"]])
            rows.append(dict(row,split=lock["cases"][str(row["episode"])]["split"]))
    train=np.asarray([r["split"]=="train" for r in rows])
    ids=np.asarray([r["episode"] for r in rows])
    assert len(set(ids[train]))==308 and len(set(ids[~train]))==70
    assert not set(ids[train])&set(ids[~train])
    role_names=sorted({tuple(r["role"]) for r in rows if r["split"]=="train"})
    role_index={key:i for i,key in enumerate(role_names)}
    pose=np.array([r["pose"] for r in rows])
    assert pose.shape==(len(rows),8)
    prior=np.c_[pose,[r["frame"]/520 for r in rows],np.eye(10)[[r["task"] for r in rows]],
                np.eye(len(role_names))[[role_index[tuple(r["role"])] for r in rows]]]
    target=np.array([[r["attained"],r["detached"]] for r in rows],dtype=np.float32)
    xyz=np.array([[r["subject"],r["receiver"]] for r in rows])
    assert np.isfinite(prior).all() and np.isfinite(xyz).all()
    return rows,train,prior,np.asarray(vectors),target,xyz


def episode_weights(rows):
    count=Counter(r["episode"] for r in rows)
    w=np.array([1/count[r["episode"]] for r in rows])
    return w/w.sum()


def standard(values,train,w,floor):
    center=np.average(values[train],axis=0,weights=w)
    scale=np.sqrt(np.average((values[train]-center)**2,axis=0,weights=w))
    scale=np.maximum(scale,floor)
    return ((values-center)/scale).astype(np.float32),center,scale


def train_head(arm,seed,X,target,xyz,train,w,draws):
    import torch
    from torch import nn
    from torch.nn import functional as F

    norm,center,scale=standard(X,train,w,1e-6)
    torch.manual_seed(seed)
    network=nn.Sequential(nn.Linear(norm.shape[1],96),nn.GELU())
    phase=nn.Linear(96,2)
    location=nn.Linear(96,6)
    optimizer=torch.optim.AdamW([*network.parameters(),*phase.parameters(),*location.parameters()],lr=.001,weight_decay=.01)
    features,labels=torch.from_numpy(norm),torch.from_numpy(target)
    y=xyz.copy()
    if arm=="relative_location":
        y[:,0]-=y[:,1]
    location_training=arm in ARMS[2:]
    loc,mean,sd=standard(y.reshape(len(y),6),train,w,.001)
    geo=torch.from_numpy(loc)
    for step in draws:
        hidden=network(features[step])
        loss=F.binary_cross_entropy_with_logits(phase(hidden),labels[step])
        if location_training:
            loss=loss+.25*F.smooth_l1_loss(location(hidden),geo[step])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        hidden=network(features[~train])
        prob=phase(hidden).sigmoid().numpy()
        point=None
        if location_training:
            point=(location(hidden).numpy()*sd+mean).reshape(-1,2,3)
            if arm=="relative_location":
                point[:,0]+=point[:,1]
    weight=dict(network=network.state_dict(),phase=phase.state_dict(),location=location.state_dict(),
                normalization=(torch.from_numpy(center),torch.from_numpy(scale)),
                geometry_norm=(torch.from_numpy(mean),torch.from_numpy(sd)),geometry_enabled=location_training)
    return prob,point,weight


def average_precision(labels,scores,weights):
    order=np.argsort(-scores,kind="stable")
    sorted_scores=scores[order]
    end=np.r_[np.flatnonzero(sorted_scores[1:]!=sorted_scores[:-1]),len(scores)-1]
    positive=np.cumsum(weights[order]*labels[order])[end]
    total=np.cumsum(weights[order])[end]
    assert positive[-1]>0
    increments=np.diff(np.r_[0.,positive])/positive[-1]
    return float(increments@(positive/total))


def metrics(rows,truth,probs,predicted,xyz):

    weight=episode_weights(rows)
    values={}
    for i,name in enumerate(("attained","detached")):
        values[name]=dict(brier=float(np.average((truth[:,i]-probs[:,i])**2,weights=weight)),
                          average_precision=average_precision(truth[:,i],probs[:,i],weight),
                          positive=int(truth[:,i].sum()))
    by_frame=defaultdict(list)
    for i,r in enumerate(rows):
        by_frame[r["episode"],r["frame"]].append(i)
    pairs=[]
    for (_,indices) in sorted(by_frame.items()):
        p=[i for i in indices if truth[i,1]]
        n=[i for i in indices if not truth[i,1]]
        for a in p:
            for b in n:
                pairs.append(dict(episode=rows[a]["episode"],correct=float(probs[a,1]>probs[b,1])+.5*float(probs[a,1]==probs[b,1])))
    values["role_ranking"]=dict(n=len(pairs),episodes=len({p["episode"] for p in pairs}),
        accuracy=float(np.average([p["correct"] for p in pairs],weights=episode_weights(pairs))) if pairs else None)
    if predicted is not None:
        position=predicted-xyz
        values["xy_cm"]=dict(subject=float(np.average(100*np.linalg.norm(position[:,0,:2],axis=1),weights=weight)),
                             receiver=float(np.average(100*np.linalg.norm(position[:,1,:2],axis=1),weights=weight)),
                             relative=float(np.average(100*np.linalg.norm(position[:,0,:2]-position[:,1,:2],axis=1),weights=weight)))
    return values


def compare(rows,truth,all_predictions):
    groups=defaultdict(list)
    for i,r in enumerate(rows):
        groups[r["task"],r["episode"]].append(i)
    keys=sorted(groups)
    per_task=[list(i for i,k in enumerate(keys) if k[0]==task) for task in range(10)]
    rng=np.random.default_rng(20261213)
    samples=np.concatenate([rng.choice(indices,(5000,len(indices)),replace=True) for indices in per_task if indices],axis=1)
    estimates={}
    for arm,control in (("visual","pose"),("relative_location","world_location"),("relative_location","visual")):
        a=np.asarray(all_predictions[arm])
        b=np.asarray(all_predictions[control])
        diff=((a-truth)**2-(b-truth)**2).mean(axis=0)
        per_episode=np.stack([diff[groups[key]].mean(axis=0) for key in keys])
        distributions=per_episode[samples].mean(axis=1)
        estimates[f"{arm}_vs_{control}"]=dict(average_brier_change=per_episode.mean(axis=0).tolist(),
            paired_episode_intervals=np.quantile(distributions,[.025,.975],axis=0).T.tolist())
    return estimates


def run(feature_job):
    import torch

    assert os.environ.get("SLURM_JOB_ID") and os.environ.get("CUDA_VISIBLE_DEVICES")==""
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    start=monotonic()
    fit_lock=HERE/"phase_visual_fit_lock_v2.json"
    frozen=read(fit_lock)
    assert all(filehash(p)==checksum for p,checksum in frozen["sources"].items())
    assert frozen["seeds"]==list(SEEDS) and frozen["steps"]==STEPS and frozen["batch"]==BATCH
    features=HERE/f"phase_visual_features_GPU_{feature_job}"
    rows,train,prior,vision,target,xyz=data(features)
    val=[r for r in rows if r["split"]=="validation"]
    w=episode_weights([r for r in rows if r["split"]=="train"])
    training=np.flatnonzero(train)
    combined=np.c_[prior,vision]
    all_predictions=defaultdict(list)
    results={}
    payload={}
    folder=HERE/f"phase_visual_fit_CPU_{os.environ['SLURM_JOB_ID']}"
    folder.mkdir()
    for seed in SEEDS:
        rng=np.random.default_rng(seed)
        draws=rng.choice(training,p=w,size=(STEPS,BATCH),replace=True)
        results[seed]={}
        for arm in ARMS:
            probabilities,predicted,weights=train_head(arm,seed,prior if arm=="pose" else combined,target,xyz,train,w,draws)
            record=metrics(val,target[~train],probabilities,predicted,xyz[~train])
            results[seed][arm]=record
            payload[f"{seed}/{arm}"]=weights
            all_predictions[arm].append(probabilities)
            print("FIT",seed,arm,record,flush=True)
    torch.save(payload,folder/"heads.pt")
    np.savez_compressed(folder/"predictions.npz",**all_predictions)
    result=dict(metrics=results,comparisons=compare(val,target[~train],all_predictions),
                steps=STEPS,batch=BATCH,seeds=list(SEEDS),training_episodes=308,validation_episodes=70,
                train_rows=int(train.sum()),validation_rows=int((~train).sum()),policy_updates=0,plus_inputs=0,
                protected_cases_read=0,seconds=monotonic()-start,feature_sha256=filehash(features/"verified.json"),
                fit_lock=filehash(fit_lock),heads=filehash(folder/"heads.pt"),predictions=filehash(folder/"predictions.npz"))
    write(folder/"verified.json",result)
    print(result["comparisons"],flush=True)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--features",type=int,required=True)
    opts=p.parse_args()
    run(opts.features)
