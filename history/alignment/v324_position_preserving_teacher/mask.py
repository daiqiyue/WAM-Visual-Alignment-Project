"""Remove outside DINO patch tokens without resetting absolute image positions."""

from argparse import ArgumentParser
from pathlib import Path
import os

import numpy as np

from v33.common import allocation, digest, now, sha, write
from v182_joint_object_localization.probe import predict, ridge, weight_by_episode
from v227_clean_metric_geometry.depth import read
from v323_local_teacher_context import context


BASE = Path(__file__).resolve().parent
PLAN = BASE / "plan.json"
ARM = "absolute_position_roi"
MARGIN = .5


def freeze(feature_job):
    p = context.checked()
    verified = context.BASE/"verified.json"
    source = context.BASE/f"GPU_{feature_job}/completed.json"
    prev = read(verified)
    assert prev["plan"] == p["identity_sha256"] and prev["source_sha256"] == sha(source)
    paths = (Path(__file__), BASE/"GPU.sbatch", BASE/"CPU.sbatch", verified, source, context.PLAN)
    plan = dict(utc=now(), source=str(source), files={str(x):sha(x) for x in paths},
                original_clean_only=True, no_policy_updates=True, same_positions=True, keep_cls_and_registers=True,
                clean_noninferiority_margin_px=MARGIN,
                scope="same original ROI and patch positions; keep only ROI patch embeddings before the encoder")
    plan["identity_sha256"] = digest(plan)
    assert not PLAN.exists()
    write(PLAN,plan)


def checked():
    p=read(PLAN)
    assert p["identity_sha256"]==digest({k:v for k,v in p.items() if k!="identity_sha256"})
    assert all(sha(f)==h for f,h in p["files"].items())
    return p


def indices(x,y,special):
    assert 0<=x<=16 and 0<=y<=16
    patches=np.arange(1024).reshape(32,32)[y:y+16,x:x+16].reshape(-1)
    return np.r_[np.arange(special),special+patches]


def extract():
    import torch
    from torch.nn import functional as F
    from transformers import Dinov2WithRegistersModel
    from v246_pregrasp_target_localization import recover_and_compare as encoder

    allocation()
    assert "H100" in torch.cuda.get_device_name().upper()
    torch.set_num_threads(4); torch.use_deterministic_algorithms(True)
    p=checked(); upstream=context.checked(); old=read(p["source"])
    all_samples=context.probe.checked()["tasks"]
    model, info=Dinov2WithRegistersModel.from_pretrained(str(encoder.DINO),local_files_only=True,output_loading_info=True)
    assert all(not info.get(k) for k in ("missing_keys","unexpected_keys","mismatched_keys","error_msgs"))
    model=model.eval().requires_grad_(False).cuda()
    special=1+model.config.num_register_tokens
    mask=model.get_head_mask(None, model.config.num_hidden_layers)
    project=torch.randn((768,32),generator=torch.Generator().manual_seed(32307)).cuda()/32**.5

    def encode(z):
        return model.layernorm(model.encoder(z,head_mask=mask,output_hidden_states=False).last_hidden_state)

    results={}
    with torch.no_grad():
        for t,rows in old["tasks"].items():
            receipt=read(upstream["raw"][t]); assert sha(receipt["archive"])==receipt["archive_sha256"]
            samples=all_samples[t]["samples"]
            selection=[i for i,r in enumerate(samples) if r["views"][context.WRIST]["in_frame"]]
            cohort=[samples[i] for i in selection]
            assert cohort == [r["sample"] for r in rows]
            with np.load(receipt["archive"],allow_pickle=False) as a:
                rgb=a["rgb"][selection,context.WRIST]
            out=[]
            for at in range(0,len(rgb),8):
                image=torch.as_tensor(rgb[at:at+8],device="cuda").permute(0,3,1,2).float()/255
                image=F.interpolate(image,(448,448),mode="bilinear",align_corners=False)
                image=(image-image.new_tensor([.485,.456,.406])[None,:,None,None])/image.new_tensor([.229,.224,.225])[None,:,None,None]
                z=model.embeddings(image)
                assert z.shape[1:] == (special+1024,768)
                if not results and at==0:
                    reference=model(pixel_values=image).last_hidden_state
                    torch.testing.assert_close(encode(z),reference,rtol=0,atol=0)
                keep=np.stack([indices(*r["origin"],special) for r in rows[at:at+8]])
                keep=torch.from_numpy(keep).cuda()
                retained=z.gather(1,keep[:,:,None].expand(-1,-1,768))
                result=encode(retained)[:,special:].reshape(-1,16,16,768)
                q=F.layer_norm(result,(768,))@project
                q=F.normalize(q-q.mean(dim=(1,2),keepdim=True),dim=-1)
                out.extend(F.avg_pool2d(q.permute(0,3,1,2),4).flatten(1).cpu().tolist())
            results[t]=out
            print("CLEAN_ABSOLUTE_POSITION_CONTEXT",t,len(out),flush=True)
    folder=BASE/f"GPU_{os.environ['SLURM_JOB_ID']}"; folder.mkdir()
    write(folder/"completed.json",dict(plan=p["identity_sha256"], full_forward_exact=True,
                                       policy_updates=0,partial_features=results))


def audit(job):
    from v166_clean_object_motion_readout.probe import slurm_done

    slurm_done(job)
    p=checked(); prev=read(context.BASE/"verified.json"); source=BASE/f"GPU_{job}/completed.json"
    result=read(source); old=read(p["source"])
    assert result["plan"]==p["identity_sha256"] and result["full_forward_exact"] and result["policy_updates"]==0
    assert result["partial_features"].keys()==old["tasks"].keys()
    records={}
    for t,rows in old["tasks"].items():
        pred=np.asarray(result["partial_features"][t])
        assert pred.shape==(len(rows),512) and np.isfinite(pred).all()
        x=np.c_[[r["proprio_time"] for r in rows],pred]
        s=[r["sample"] for r in rows]
        y=np.asarray([r["views"][context.WRIST]["pixel_128"] for r in s])/128
        train=np.array([r["split"]=="train" for r in s]); episodes=np.asarray([r["episode"] for r in s])
        assert episodes[~train].tolist()==prev["rows"][t]["episodes"]
        model=ridge(x[train],y[train],weight_by_episode(episodes[train]),.7)
        records[t]=np.linalg.norm((predict(x[~train],model).clip(0,1)-y[~train])*128,axis=-1)
    intervals={}
    draws=np.random.default_rng(324).integers(0,10,(10000,10))
    for a in context.ARMS:
        deltas=np.asarray([(y-prev["rows"][t]["errors"][a]).mean() for t,y in records.items()])
        intervals[a]=np.quantile(deltas[draws].mean(axis=1),[.025,.975]).tolist()
    dest=BASE/"verified.json"; assert not dest.exists()
    write(dest,dict(utc=now(),plan=p["identity_sha256"],source_sha256=sha(source),no_plus_read=True,
        mean_px=float(np.concatenate(list(records.values())).mean()), task_bootstrap_95_new_minus=intervals,
        passes_clean_gate=intervals[context.ARMS[0]][1]<0 and intervals[context.ARMS[1]][1]<=MARGIN,
        held_px={t:x.tolist() for t,x in records.items()}))


if __name__=="__main__":
    q=ArgumentParser(description=__doc__)
    q.add_argument("stage",choices=("freeze","extract","audit"));q.add_argument("args",nargs="*")
    a=q.parse_args(); {"freeze":freeze,"extract":extract,"audit":audit}[a.stage](*a.args)
