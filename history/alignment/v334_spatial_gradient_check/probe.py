"""Measure the relation between spatial supervision and clean control gradients."""

from argparse import ArgumentParser
import os
from pathlib import Path

import numpy as np

from v33.common import ROOT, allocation, digest, now, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v227_clean_metric_geometry.depth import read
from v331_current_spatial_edges import train


BASE=Path(__file__).resolve().parent
PLAN=BASE/"plan.json"
STAGE=train.BASE/"verified_stage_10750.json"
RUN=train.BASE/"GPU_7233041_full"


def freeze():
    raw=train.checked()
    stage=read(STAGE)
    assert stage["plan"]==raw["identity_sha256"] and stage["confirmed_updates"]==750
    assert stage["vs_initial"]["spatial"]["delta95"][1]<0<stage["vs_initial"]["mae"]["delta95"][0]
    assert all(sha(f)==h for f,h in stage["evidence"].items())
    exp=RUN/"checkpoint_10750_receipt.json"
    ckpt=read(exp)
    assert ckpt["sha256"]==stage["checkpoint"]==sha(ckpt["path"])
    assets=ROOT/"dataset_split_v3.json"
    index={r["episode_index"]:r for r in read(assets)["episodes"]}
    fixed={}
    for s in raw["schedule"]:
        window=s["window"]
        episode=index[window["episode_index"]]
        assert episode["split"]==window["split"]=="train"
        # Match early, middle and late phases and leave enough frames for the ordinary video objective.
        if window["frame"]+25>=episode["length"]:
            continue
        phase=(3*window["frame"])//episode["length"]
        key=(episode["task_index"],phase)
        fixed.setdefault(key,s)
    assert len(fixed)==30
    files=(Path(__file__),BASE/"GPU.sbatch",BASE/"CPU.sbatch",assets,train.PLAN,STAGE,exp,RUN/"weight.json",
           Path(train.__file__),Path(train.objective.__file__))
    p=dict(utc=now(),original_clean_training_windows=[fixed[k] for k in sorted(fixed)],
           checkpoint=ckpt,source_allocation=stage["job"],source_train_plan=raw["identity_sha256"],
           weight=read(RUN/"weight.json")["weight"],no_plus_read=True,no_optimizer_steps=True,new_rollouts=0,
           primary="gradient cosine and magnitude ratio on actual trainable video LoRA and native bridge",
           other_metric="AdamW variance-preconditioned first-order alignment, excluding momentum and global clipping",
           sources={str(f):sha(f) for f in files})
    p["identity_sha256"]=digest(p)
    assert not PLAN.exists()
    write(PLAN,p)


def checked():
    p=read(PLAN)
    assert p["identity_sha256"]==digest({k:v for k,v in p.items() if k!="identity_sha256"})
    assert all(sha(f)==h for f,h in p["sources"].items())
    return p


def statistics(action,video,aux,variance,weight):
    import torch

    rows=[]
    for a,b,c,var in zip(action,video,aux,variance,strict=True):
        if a is None and b is None and c is None:
            continue
        proxy=next(t for t in (a,b,c) if t is not None).float()
        z=torch.zeros_like(proxy)
        a,b,c=[z if x is None else x.float() for x in (a,b,c)]
        base=a+b
        data=(a.square().sum(),base.square().sum(),c.square().sum(),(a*c).sum(),(base*c).sum())
        if var is None:
            scaled=(z.sum(),z.sum())
        else:
            d=var.float().sqrt()+1e-8
            scaled=((a*base/d).sum(),(a*c/d).sum())
        rows.append(torch.stack((*data,*scaled)))
    a2,b2,c2,ac,bc,projected_base,projected_aux=torch.stack(rows).sum(0).cpu().numpy().astype(float)
    values=(a2,b2,c2,ac,bc,projected_base,projected_aux)
    assert np.isfinite(values).all() and min(a2,b2,c2)>0
    return dict(action_norm=a2**.5,native_action_video_norm=b2**.5,aux_norm=c2**.5,
                cos_action=ac/(a2*c2)**.5,cos_action_video=bc/(b2*c2)**.5,
                weighted_to_action=weight*(c2/a2)**.5,weighted_to_action_video=weight*(c2/b2)**.5,
                projected_base=projected_base,weighted_projected_aux=weight*projected_aux)


def run():
    import torch
    from v6.data import Windows
    from v67_arps.utils import fingerprint
    from v92_checkpoint_io.checkpoint import load
    from v124_future_noise_medoid import screen
    from v168_clean_object_motion_alignment.qualify import optimizer

    node=allocation()
    assert "H100" in torch.cuda.get_device_name().upper()
    torch.set_num_threads(6)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    p=checked()
    base=train.checked()
    assert p["source_train_plan"]==base["identity_sha256"]
    path=BASE/f"GPU_{os.environ['SLURM_JOB_ID']}"
    path.mkdir()
    target=train.teacher_model()
    rt=screen.restore(path/"runtime",screen.checked())
    opt=optimizer(rt)
    video_ids={id(w) for w in rt.e.transformer.parameters() if w.requires_grad}
    bridge_ids={id(w) for w in rt.model.action_model.bridge.parameters() if w.requires_grad}
    assert video_ids and bridge_ids and not video_ids&bridge_ids
    groups={name:[w for w in rt.model.parameters() if id(w) in ids]
            for name,ids in (("video_lora",video_ids),("native_bridge",bridge_ids))}
    params=[*groups["video_lora"],*groups["native_bridge"]]
    n=len(groups["video_lora"])
    data=Windows("train")
    results={}
    for step,receipt,plan in ((10000,base["checkpoint"]["receipt"],read(base["anchor_plan"])),
                              (10750,p["checkpoint"],base)):
        assert load(receipt,rt,plan,opt)["step"]==step
        initial=fingerprint(rt.model)
        if step==10000:
            assert initial==base["checkpoint"]["fingerprint"]
        var=tuple(opt.state[w].get("exp_avg_sq") for w in params)
        assert all(x is not None for x in var)
        rows=[]
        for spec in p["original_clean_training_windows"]:
            item=data.at(spec["window"])
            assert item["split"]=="train" and item["key"]==spec["key"]
            i=spec["index"]
            rt.train_mode()
            action,mem=train.actor_memory(rt,item,i)
            edge,_=train.objective.spatial_loss(mem,target(item["current"]))
            g=torch.autograd.grad(action,params,allow_unused=True,retain_graph=True)
            h=torch.autograd.grad(edge,params,allow_unused=True)
            v=tuple(None for _ in params)
            if item["future_valid"].all():
                video=rt.video_training_pass(item["current"],item["future_rgb"],110000+i)
                v=torch.autograd.grad(video,params,allow_unused=True)
            record={}
            for name,part in (("video_lora",slice(0,n)),("native_bridge",slice(n,None))):
                record[name]=statistics(g[part],v[part],h[part],var[part],p["weight"])
            rows.append(dict(window=spec["window"],key=item["key"],video_available=bool(item["future_valid"].all()),stats=record))
            if len(rows)%10==0:
                print("FROZEN_CLEAN_GRADIENT_PAIRS",step,len(rows),flush=True)
        assert fingerprint(rt.model)==initial and all(w.grad is None for w in rt.model.parameters())
        results[str(step)]=rows
    write(path/"completed.json",dict(utc=now(),plan=p["identity_sha256"],rows=results,
                                     step_count=0,new_rollouts=0,no_plus_read=True,node=node["NodeList"]))


def audit(job):
    slurm_done(job)
    p=checked()
    path=BASE/f"GPU_{job}/completed.json"
    raw=read(path)
    assert raw["plan"]==p["identity_sha256"] and raw["no_plus_read"] and raw["step_count"]==raw["new_rollouts"]==0
    table={}
    for step,rows in raw["rows"].items():
        assert [(r["key"],r["window"]) for r in rows]==[(s["key"],s["window"]) for s in p["original_clean_training_windows"]]
        assert len(rows)==30
        out={}
        for group in ("video_lora","native_bridge"):
            metrics=[r["stats"][group] for r in rows]
            def field(key):
                return np.array([r[key] for r in metrics])
            out[group]=dict(cos_action_median=float(np.median(field("cos_action"))),
                            cos_action_video_median=float(np.median(field("cos_action_video"))),
                            negative_action_pairs=int((field("cos_action")<0).sum()),
                            negative_action_video_pairs=int((field("cos_action_video")<0).sum()),
                            weighted_to_action_video_median=float(np.median(field("weighted_to_action_video"))),
                            weighted_to_action_video_p95=float(np.quantile(field("weighted_to_action_video"),.95)),
                            negative_preconditioned_aux=int((field("weighted_projected_aux")<0).sum()))
        table[step]=out
    assert set(table)=={"10000","10750"}
    dst=BASE/"verified.json"
    assert not dst.exists()
    write(dst,dict(utc=now(),plan=p["identity_sha256"],new_training=0,no_plus=True,
                   diagnostic_only=True,table=table,source_sha256=sha(path),rows=raw["rows"]))
    print(table,flush=True)


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("freeze","run","audit"))
    cli.add_argument("extra",nargs="*")
    a=cli.parse_args()
    {"freeze":freeze,"run":run,"audit":audit}[a.stage](*a.extra)
