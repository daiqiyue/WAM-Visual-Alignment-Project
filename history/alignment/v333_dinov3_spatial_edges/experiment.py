"""Run the teacher-only DINOv3 contrast of the locked spatial edge experiment."""

from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch

from v33.common import digest, now, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v227_clean_metric_geometry.depth import read
from v331_current_spatial_edges import archive, audit, evaluate, milestone, objective, train
from v332_spatial_teacher_transfer import probe


BASE = Path(__file__).resolve().parent
PLAN = BASE/"plan.json"
OUT = BASE/"development"


def prepare():
    original=train.checked()
    evidence=probe.BASE/"verified.json"
    results=read(evidence)
    slurm_done("7233188")
    assert results["plan"]==probe.checked()["identity_sha256"] and results["no_fit"]
    assert results["cases"]==120 and results["clean_held_episodes"]==71
    assert all(sha(f)==h for f,h in results["sources"].items())
    for teacher in ("v2","v3"):
        clean=results["clean_temporal"][teacher]["edge_magnitude"]
        assert clean["episodes"]==71 and clean["near_smaller"]==[71,71]
    media=(probe.DINO3/"model.safetensors",probe.DINO3/"config.json")
    files=(Path(__file__),train.PLAN,Path(train.__file__),Path(audit.__file__),
           Path(evaluate.__file__),Path(archive.__file__),*media,
           *(BASE/f for f in ("GPU.sbatch","CPU.sbatch","DEVELOPMENT_GPU.sbatch","DEVELOPMENT_CPU.sbatch")))
    p={k:v for k,v in original.items() if k not in ("identity_sha256","utc","stage","sources")}
    paths={f:h for f,h in original["sources"].items() if Path(f).parent!=train.DINO}
    paths.update({str(f):sha(f) for f in files})
    p.update(utc=now(),sources=paths,teacher="DINOv3 ViT-B/16",
             stage="same original RGB, 448 input, centered normalized 14x14 grid; DINOv3",
             matched_dinov2_plan=original["identity_sha256"],
             motivation_only_old_development_diagnostic=str(evidence),
             diagnostic_not_used_as_training_data=True,
             change="frozen descriptor only; same loss and weight calibration rule, each arm calibrates on its own original clean gradients")
    assert p["schedule"]==original["schedule"] and p["checkpoint"]==original["checkpoint"]
    p["identity_sha256"]=digest(p)
    assert not PLAN.exists()
    write(PLAN,p)
    print("DINO3_SPATIAL_PLAN",p["identity_sha256"],flush=True)


def teacher():
    import numpy as np
    import torch
    from torch.nn import functional as F
    from transformers import DINOv3ViTModel

    model,info=DINOv3ViTModel.from_pretrained(str(probe.DINO3),local_files_only=True,output_loading_info=True)
    assert all(not info.get(k) for k in ("missing_keys","unexpected_keys","mismatched_keys","error_msgs"))
    model.eval().requires_grad_(False).cuda()

    @torch.no_grad()
    def targets(current):
        rgb=np.stack([current.image,current.wrist_image])
        assert rgb.shape==(2,256,256,3) and rgb.dtype==np.uint8
        rgb=torch.from_numpy(rgb).permute(0,3,1,2).cuda().float()/255
        rgb=F.interpolate(rgb,(448,448),mode="bilinear",align_corners=False)
        rgb=(rgb-rgb.new_tensor([.485,.456,.406])[None,:,None,None])/rgb.new_tensor([.229,.224,.225])[None,:,None,None]
        tokens=model(pixel_values=rgb).last_hidden_state[:,1+model.config.num_register_tokens:]
        assert tokens.shape==(2,784,768)
        pooled=F.interpolate(tokens.transpose(1,2).reshape(2,768,28,28),(14,14),mode="area")
        grid=F.layer_norm(pooled.flatten(2).transpose(1,2),(768,))
        grid=F.normalize(grid-grid.mean(dim=1,keepdim=True),dim=-1)
        return objective.profiles(grid.reshape(2,14,14,768))

    return targets


def run(stage,args):
    with (patch.multiple(train,BASE=BASE,PLAN=PLAN,teacher_model=teacher),
          patch.multiple(evaluate,BASE=BASE,OUT=OUT,REGISTRY=OUT/"registry.json")):
        if stage=="score":
            assert args[0]==evaluate.ARM
            evaluate.score(int(args[1]))
            return
        action={"smoke":lambda:train.run("smoke"),"full":lambda smoke:train.run("full",smoke),
                "audit":audit.verify,"milestones":milestone.watch,"archive":archive.publish,
                "dispatch":evaluate.dispatch}
        action[stage](*args)


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("prepare","smoke","full","audit","milestones","archive","dispatch","score"))
    cli.add_argument("args",nargs="*")
    a=cli.parse_args()
    prepare() if a.stage=="prepare" else run(a.stage,a.args)
