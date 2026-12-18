"""Reload all six learned pair heads and audit paired clean validation contrasts."""
from argparse import ArgumentParser
from collections import defaultdict
import os
from pathlib import Path

import numpy as np

from continue_native import filehash,read,write
from fit import ARMS,paired_score
from gate import FEATURES,FIT,HERE as GATE_HOME,SEEDS
from tail import DEST
from visual_fit_cpu import data

HERE=Path(__file__).resolve().parent


def interval(delta, anchors, rows):
    values=defaultdict(lambda: defaultdict(list))
    for value,i in zip(delta,anchors,strict=True):
        row=rows[i]
        values[row["task"]][row["episode"]].append(value)
    rnd=np.random.default_rng(20261214)
    boot=[]
    for task in sorted(values):
        a=np.array([np.mean(v) for v in values[task].values()])
        boot.append(a[rnd.integers(0,len(a),(5000,len(a)))])
    repeated=np.concatenate(boot,axis=1).mean(axis=1)
    mean=np.mean([np.mean(v) for batch in values.values() for v in batch.values()])
    return dict(delta=float(mean),descriptive_interval=np.quantile(repeated,[.025,.975]).tolist())


def run(fit_job,support_job):
    import torch
    from torch import nn
    assert os.environ.get("CUDA_VISIBLE_DEVICES")==""
    torch.set_num_threads(2)
    path=DEST/f"pose_matched_{fit_job}"
    locked=read(path/"verified.json")
    assert locked["heads"]==filehash(path/"heads.pt")
    assert locked["predictions"]==filehash(path/"predictions.npz")
    assert locked["source_calibration"]==filehash(FIT/"verified.json")
    support=read(HERE/f"support_{support_job}.json")
    assert locked["support"]==filehash(HERE/f"support_{support_job}.json") and not locked["plus_inputs"]
    rows,fit,pose,vis,y,xyz=data(FEATURES)
    selected=np.flatnonzero(~fit)
    assert len(selected)==1931
    all_x=np.c_[pose,vis][selected]
    predicted={}
    world_location={}
    state=torch.load(path/"heads.pt",map_location="cpu",weights_only=True)
    error_max=0.
    with np.load(path/"predictions.npz",allow_pickle=False) as site,torch.no_grad():
        for arm in ARMS:
            predicted[arm]=[]
            world_location[arm]=[]
            for n,seed in enumerate(SEEDS):
                saved=state[f"{seed}/{arm}"]
                mean,scale=(x.numpy() for x in saved["normalization"])
                x=torch.from_numpy(((all_x-mean)/scale).astype(np.float32))
                enc=nn.Sequential(nn.Linear(x.shape[1],96),nn.GELU())
                phase=nn.Linear(96,2)
                geo=nn.Linear(96,6)
                for mdl,k in ((enc,"network"),(phase,"phase"),(geo,"location")):
                    mdl.load_state_dict(saved[k])
                hidden=enc(x)
                predictions=phase(hidden).sigmoid().numpy()
                np.testing.assert_allclose(predictions,site[arm][n],rtol=1e-6,atol=2e-7)
                error_max=max(error_max,float(np.abs(predictions-site[arm][n]).max()))
                logits=geo(hidden).numpy()
                decoded=(logits*saved["geometry_norm"][1].numpy()+saved["geometry_norm"][0].numpy()).reshape(-1,2,3)
                err=(decoded[:,0,:2]-xyz[selected,0,:2]+xyz[selected,1,:2])
                relative=np.linalg.norm(err,axis=-1)*100
                report=locked["results"][arm][str(seed)]
                weights=defaultdict(int)
                for i in selected:
                    weights[rows[i]["episode"]]+=1
                measured=np.average(relative,weights=[1/weights[rows[i]["episode"]] for i in selected])
                np.testing.assert_allclose(measured,report["probs"]["xy_cm"]["relative"],rtol=1e-6,atol=1e-6)
                world_location[arm].append(float(measured))
                predicted[arm].append(predictions)
    with np.load(FIT/"predictions.npz",allow_pickle=False) as base:
        predicted.update({k:base[k] for k in ("pose","visual","relative_location")})
    lookup={i:k for k,i in enumerate(selected)}
    pairs=support["validation"]
    pos=[e["positive"] for e in pairs]
    neg=[e["negative"] for e in pairs]
    left=[lookup[i] for i in pos]
    right=[lookup[i] for i in neg]
    mean_detached={k:np.asarray(p).mean(0)[:,1] for k,p in predicted.items()}
    pair_acc={}
    margins={}
    for a,p in mean_detached.items():
        margins[a]=p[left]-p[right]
        whole=np.zeros((len(rows),2))
        whole[selected,1]=p
        pair_acc[a]=paired_score(rows,pairs,whole)
    controls=("relative_random","relative_location","visual")
    differences={}
    for k in controls:
        a=np.asarray(predicted["relative_matched"])
        b=np.asarray(predicted[k])
        full=((a-y[selected])**2-(b-y[selected])**2).mean(0)[:,1]
        differences[k]=dict(margin=interval(margins["relative_matched"]-margins[k],pos,rows),
                            pair_correct=interval((margins["relative_matched"]>0).astype(float)+.5*(margins["relative_matched"]==0)-
                                                  (margins[k]>0).astype(float)-.5*(margins[k]==0),pos,rows),
                            detached_brier=interval(full,selected,rows))
    write(path/"independent.json",dict(fitting_receipt=filehash(path/"verified.json"),models_recovered=len(state),
        max_probability_error=error_max, validation_rows=len(selected),ensemble_pair_results=pair_acc,
        intervals=differences,relative_xy_error_cm=world_location,protected_cases_read=0))
    print(pair_acc)
    print(differences)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("fit",type=int);p.add_argument("support",type=int)
    a=p.parse_args()
    run(a.fit,a.support)
