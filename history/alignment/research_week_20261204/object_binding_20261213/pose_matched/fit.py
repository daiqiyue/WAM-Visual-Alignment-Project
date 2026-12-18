"""Learn a receiver-relative, phase-discriminative readout on natural clean counterexamples."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
import fcntl
import os
from pathlib import Path
from time import monotonic

import numpy as np

from continue_native import ROOT,filehash,read,write
from gate import FEATURES,FIT, SEEDS
from tail import CAP,DEST,TEAM,disk_use
from visual_fit_cpu import BATCH,STEPS,data,episode_weights,metrics,standard

HERE=Path(__file__).resolve().parent
ARMS=("relative_random","relative_matched")
PAIR_WEIGHT=.25
SPACE_CHARGE=16*1024**2


def pair_control(rows, options, seed):
    rng=np.random.default_rng(seed+20261214)
    groups=defaultdict(list)
    for i,row in enumerate(rows):
        if row["split"]=="train" and not row["detached"]:
            groups[(row["task"],tuple(row["role"]))].append(i)
    control={}
    for i in sorted(options):
        row=rows[i]
        valid=[j for j in groups[row["task"],tuple(row["role"])] if rows[j]["episode"]!=row["episode"]]
        assert valid and options[i] in valid
        control[i]=int(rng.choice(valid))
    return control


def prepare(job):
    with (ROOT/"alignment/v107_action_key_main/storage.lock").open("a") as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        before=disk_use(TEAM)
        assert before+SPACE_CHARGE<CAP,(before,SPACE_CHARGE,CAP)
        out=DEST/f"pose_matched_{job}"
        out.mkdir()
    return out,before


def train(x,y,geo,draws,partners,seed):
    import torch
    from torch import nn
    from torch.nn import functional as F

    torch.manual_seed(seed)
    network=nn.Sequential(nn.Linear(x.shape[1],96),nn.GELU())
    phase=nn.Linear(96,2)
    location=nn.Linear(96,6)
    optim=torch.optim.AdamW([*network.parameters(),*phase.parameters(),*location.parameters()],
                            lr=.001,weight_decay=.01)
    xv,yv,geom=[torch.from_numpy(t) for t in (x,y,geo)]
    pairs_used=0
    for step in draws:
        hidden=network(xv[step])
        prediction=phase(hidden)
        loss=F.binary_cross_entropy_with_logits(prediction,yv[step])+.25*F.smooth_l1_loss(location(hidden),geom[step])
        neg=partners[step]
        selected=neg>=0
        if selected.any():
            n=phase(network(xv[neg[selected]]))[:,1]
            p=prediction[selected,1]
            loss=loss+PAIR_WEIGHT*F.softplus(n-p).mean()
            pairs_used+=int(selected.sum())
        optim.zero_grad(set_to_none=True)
        loss.backward()
        optim.step()
    return network,phase,location,pairs_used


def paired_score(rows, pair, scores):
    pos=[e["positive"] for e in pair]
    neg=[e["negative"] for e in pair]
    volume=Counter(rows[i]["episode"] for i in pos)
    weights=[1/volume[rows[i]["episode"]] for i in pos]
    margins=scores[pos,1]-scores[neg,1]
    return dict(pairs=len(pos),positive_episodes=len(volume),
                episode_accuracy=float(np.average((margins>0)+.5*(margins==0),weights=weights)),
                episode_margin=float(np.average(margins,weights=weights)))


def baseline_results(rows,train,pairs,y,xyz):
    idx=np.flatnonzero(~train)
    val=[rows[i] for i in idx]
    result={}
    with np.load(FIT/"predictions.npz",allow_pickle=False) as bank:
        for arm in ("pose","visual","world_location","relative_location"):
            result[arm]={}
            for i,seed in enumerate(SEEDS):
                valid=bank[arm][i]
                raw=np.zeros((len(rows),2))
                raw[~train]=valid
                probabilities=metrics(val,y[~train],valid,None,xyz[~train])
                result[arm][seed]=dict(probs=probabilities,matched=paired_score(rows,pairs,raw))
    return result


def run(support_job):
    import torch
    assert not torch.cuda.is_available() and os.environ.get("CUDA_VISIBLE_DEVICES")==""
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    started=monotonic()
    lock=read(HERE/"fit_lock.json")
    assert all(filehash(p)==h for p,h in lock["sources"].items())
    support=read(HERE/f"support_{support_job}.json")
    assert support["features"]==filehash(FEATURES/"verified.json") and support["plus_inputs"]==support["protected_cases_read"]==0
    rows,split,prior,vision,truth,xyz=data(FEATURES)
    pools={item["positive"]:item["negative"] for item in support["train"]}
    assert len(pools)==len(support["train"]) and all(split[i] and split[j] for i,j in pools.items())
    pairs=support["validation"]
    assert all(not split[r["positive"]] and not split[r["negative"]] for r in pairs)
    assert all(tuple(rows[i]["role"])==tuple(rows[j]["role"]) and rows[i]["detached"] and not rows[j]["detached"]
               for i,j in [*pools.items(), *((r["positive"],r["negative"]) for r in pairs)])
    result=baseline_results(rows,split,pairs,truth,xyz)
    x=np.c_[prior,vision]
    train_rows=[r for r in rows if r["split"]=="train"]
    valid_rows=[r for r in rows if r["split"]=="validation"]
    weights=episode_weights(train_rows)
    x,mu,sd=standard(x,split,weights,1e-6)
    y=xyz.copy()
    y[:,0]-=y[:,1]
    geon,geo_mu,geo_sd=standard(y.reshape(len(y),6),split,weights,.001)
    out,before=prepare(os.environ["SLURM_JOB_ID"])
    weights_saved={}
    arrays=defaultdict(list)
    for arm in ARMS:
        result[arm]={}
        for seed in SEEDS:
            rng=np.random.default_rng(seed)
            chosen=rng.choice(np.flatnonzero(split),size=(STEPS,BATCH),replace=True,p=weights)
            lookup=pools if arm=="relative_matched" else pair_control(rows,pools,seed)
            partners=np.full(len(rows),-1,dtype=int)
            for a,b in lookup.items():
                partners[a]=b
            backbone,head,location,used=train(x,truth,geon,chosen,partners,seed)
            with torch.no_grad():
                latent=backbone(torch.as_tensor(x[~split]))
                p=head(latent).sigmoid().numpy()
                g=(location(latent).numpy()*geo_sd+geo_mu).reshape(-1,2,3)
                g[:,0]+=g[:,1]
            frame=np.zeros((len(rows),2))
            frame[~split]=p
            result[arm][seed]=dict(probs=metrics(valid_rows,truth[~split],p,g,xyz[~split]),
                                   matched=paired_score(rows,pairs,frame),training_pairs_used=used)
            arrays[arm].append(p)
            weights_saved[f"{seed}/{arm}"]=dict(network=backbone.state_dict(),phase=head.state_dict(),
                location=location.state_dict(),normalization=(torch.from_numpy(mu),torch.from_numpy(sd)),
                geometry_norm=(torch.from_numpy(geo_mu),torch.from_numpy(geo_sd)),geometry_enabled=True)
            print("FIT",arm,seed,result[arm][seed],flush=True)
    state=out/"heads.pt"
    torch.save(weights_saved,state)
    forecast=out/"predictions.npz"
    np.savez_compressed(forecast,**arrays)
    current=disk_use(TEAM)
    assert current<CAP
    write(out/"verified.json",dict(fit_lock=filehash(HERE/"fit_lock.json"),source_calibration=filehash(FIT/"verified.json"),
             features=filehash(FEATURES/"verified.json"), support=filehash(HERE/f"support_{support_job}.json"),
             support_counts=support["counts"], train_rows=int(split.sum()),validation_rows=int((~split).sum()),
             heads=filehash(state),predictions=filehash(forecast),results=result,steps=STEPS,pair_weight=PAIR_WEIGHT,
             seeds=list(SEEDS),matched_candidate_count=len(pools),protected_cases_read=0,plus_inputs=0,
             elapsed=monotonic()-started,storage_before=before,storage_after=current))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("support",type=int)
    run(p.parse_args().support)
