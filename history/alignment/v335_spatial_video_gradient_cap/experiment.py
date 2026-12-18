"""Keep spatial supervision while bounding its update on video LoRA."""

from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch

import numpy as np

from v33.common import digest, now, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v227_clean_metric_geometry.depth import read
from v331_current_spatial_edges import archive, audit, evaluate, milestone, train


BASE = Path(__file__).resolve().parent
PLAN = BASE / "plan.json"
OUT = BASE / "development"
VIDEO_FRACTION = .25
DIAGNOSTIC = BASE.parent/"v334_spatial_gradient_check/verified.json"


def prepare():
    original=train.checked()
    src=read(DIAGNOSTIC)
    slurm_done("7233282")
    assert src["no_plus"] and src["new_training"]==0
    assert all(s["video_lora"]["weighted_to_action_video_median"]>1 and
               s["native_bridge"]["weighted_to_action_video_median"]<.1 for s in src["table"].values())
    files=(Path(__file__),train.PLAN,DIAGNOSTIC,Path(train.__file__),Path(audit.__file__),
           Path(evaluate.__file__),BASE/"GPU.sbatch",BASE/"CPU.sbatch",
           BASE/"DEVELOPMENT_GPU.sbatch",BASE/"DEVELOPMENT_CPU.sbatch")
    p={k:v for k,v in original.items() if k not in ("identity_sha256","utc","sources")}
    p.update(utc=now(),matched_dinov2_plan=original["identity_sha256"],
             intervention="Only extra DINOv2 gradient on video LoRA is capped relative to current batch ordinary action+video",
             video_lora_max_aux_fraction=VIDEO_FRACTION,unchanged_bridge_gradient=True,
             sources={**original["sources"],**{str(f):sha(f) for f in files}})
    p["identity_sha256"]=digest(p)
    assert not PLAN.exists()
    write(PLAN,p)


def group_cap(ordinary, auxiliary):
    assert ordinary>=0 and auxiliary>=0 and np.isfinite([ordinary,auxiliary]).all()
    return min(1.,VIDEO_FRACTION*ordinary/auxiliary) if auxiliary else 1.


def step(runtime,opt,data,row,targets,weight,enabled,inspect=False):
    import torch

    index=row["index"]
    item=data.at(row["window"])
    assert item["split"]=="train" and item["key"]==row["key"]
    runtime.train_mode()
    opt.zero_grad(set_to_none=True)
    action,memories=train.actor_memory(runtime,item,index)
    auxiliary=None
    gradient=None
    norms=None
    action.backward(retain_graph=enabled)
    if enabled:
        auxiliary,_=train.objective.spatial_loss(memories,targets(item["current"]))
        video_params=[p for p in runtime.e.transformer.parameters() if p.requires_grad]
        bridge=[p for p in runtime.model.action_model.bridge.parameters() if p.requires_grad]
        assert video_params and bridge
        read_params=[*video_params,*bridge]
        requested=read_params
        if inspect:
            known={id(p) for p in read_params}
            others=[p for p in runtime.model.parameters() if p.requires_grad and id(p) not in known]
            requested=[*memories,*read_params,*others]
        aux=torch.autograd.grad(weight*auxiliary,requested,allow_unused=True)
        if inspect:
            cells=train.objective.gradient_support(aux[:8])
            assert all(g is None or not torch.count_nonzero(g) for g in aux[8+len(read_params):])
            aux=aux[8:8+len(read_params)]
    video=None
    if item["future_valid"].all():
        v=runtime.video_training_pass(item["current"],item["future_rgb"],110000+index)
        v.backward()
        video=float(v.detach())
    cap=None
    if enabled:
        count=len(video_params)
        unscaled=train.norms(aux[:count])
        normal=train.norms([p.grad for p in video_params])
        cap=group_cap(normal,unscaled)
        norms=[normal,unscaled,unscaled*cap]
        with torch.no_grad():
            for i,(p,g) in enumerate(zip(read_params,aux,strict=True)):
                if g is None:
                    continue
                scale=cap if i<count else 1.
                if p.grad is None:
                    p.grad=g.detach()*scale
                else:
                    p.grad.add_(g,alpha=scale)
        if inspect:
            assert 0.<unscaled*cap<=VIDEO_FRACTION*normal+1e-8
            gradient=dict(video_lora=unscaled*cap,current_cells=cells,future_direct_zero=True,
                          video_lora_before_cap=unscaled,native_action_video=normal,cap=cap)
    clip=torch.nn.utils.clip_grad_norm_([p for p in runtime.model.parameters() if p.requires_grad],1.)
    assert torch.isfinite(clip) and torch.isfinite(action)
    opt.step()
    return dict(step=index+1,key=item["key"],action=float(action.detach()),video=video,
                spatial=None if auxiliary is None else float(auxiliary.detach()),gradient=gradient,
                video_aux_scale=cap,video_gradient_norms=norms)


def verify(smoke_job,full_job):
    from v216_contact_direct.live_readback import json_lines

    trace=json_lines(BASE/f"GPU_{full_job}_full"/"updates.jsonl")
    assert len(trace)==5000
    for r in trace[3:]:
        normal,unscaled,applied=r["video_gradient_norms"]
        assert r["video_aux_scale"]==group_cap(normal,unscaled)
        assert applied==unscaled*r["video_aux_scale"] and 0<=applied<=VIDEO_FRACTION*normal+1e-8
    audit.verify(smoke_job,full_job)


def run(stage,args):
    with (patch.multiple(train,BASE=BASE,PLAN=PLAN,step=step),
          patch.multiple(evaluate,BASE=BASE,OUT=OUT,REGISTRY=OUT/"registry.json")):
        if stage=="score":
            assert args[0]==evaluate.ARM
            evaluate.score(int(args[1]))
            return
        action={"smoke":lambda:train.run("smoke"),"full":lambda smoke:train.run("full",smoke),
                "audit":verify,"milestones":milestone.watch,"archive":archive.publish,
                "dispatch":evaluate.dispatch}
        action[stage](*args)


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("prepare","smoke","full","audit","milestones","archive","dispatch","score"))
    cli.add_argument("extra",nargs="*")
    a=cli.parse_args()
    prepare() if a.stage=="prepare" else run(a.stage,a.extra)
