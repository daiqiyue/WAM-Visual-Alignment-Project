"""Measure spatial teacher-target drift without fitting on LIBERO-Plus."""

from argparse import ArgumentParser
import os
from pathlib import Path

import numpy as np

from v33.common import ROOT, allocation, digest, now, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v227_clean_metric_geometry.depth import read
from v246_pregrasp_target_localization.recover_and_compare import DINO, teacher_grid
from v329_calibration_same_state import same_state
from v331_current_spatial_edges import objective


BASE = Path(__file__).resolve().parent
PLAN = BASE/"plan.json"
DINO3 = ROOT/"alignment/assets/facebook/dinov3-vitb16-pretrain-lvd1689m"
SPLIT = ROOT/"dataset_split_v3.json"
MODES = ("affinity", "edge_magnitude", "edge_rank")
TEACHERS = ("v2", "v3")


def freeze():
    prior = same_state.checked()
    assert len(prior["pairs"])==120
    frames, pairs = {}, {}
    for key,r in prior["records"].items():
        file = Path(r["observation"])
        assert sha(file)==prior["sources"][str(file)]
        frames[key]=dict(path=str(file),sha256=prior["sources"][str(file)],guard=r["guard"])
    for key,anchor in prior["pairs"].items():
        r=prior["records"][key]["receipt"]
        other=f"clean_t{r['task_index']:02d}_i{15-r['init_state_id']:02d}"
        assert other!=anchor and other in frames and r["init_state_id"] in (7,8)
        pairs[key]=dict(anchor=anchor,other=other,category=r["category"],task=r["task_index"])
    held=[]
    for r in read(SPLIT)["episodes"]:
        if r["split"]!="validation":
            continue
        t=r["length"]//3
        assert t+24<r["length"]
        held.append(dict(episode=r["episode_index"],task=r["task_index"],frame=t))
    assert len(frames)==140 and len(held)==71
    paths = (Path(__file__),BASE/"GPU.sbatch",BASE/"CPU.sbatch",same_state.PLAN,SPLIT,
             Path(objective.__file__),DINO/"model.safetensors",DINO/"config.json",
             DINO3/"model.safetensors",DINO3/"config.json")
    p=dict(utc=now(),source=prior["identity_sha256"],frames=frames,pairs=pairs,held=held,
           modes=MODES,teachers=TEACHERS,views=["external","wrist"],
           primary="task-weighted background median same-state drift relative to different clean init",
           checks=["identification against different clean init","original clean short-vs-long temporal discrimination"],
           no_model_fit=True,no_configuration_selection=True,new_rollouts=0,
           files={str(f):sha(f) for f in paths})
    p["identity_sha256"]=digest(p)
    assert not PLAN.exists()
    write(PLAN,p)


def checked():
    p=read(PLAN)
    assert p["identity_sha256"]==digest({k:v for k,v in p.items() if k!="identity_sha256"})
    assert all(sha(f)==h for f,h in p["files"].items())
    assert p["no_model_fit"] and p["no_configuration_selection"]
    return p


def descriptors(grid):
    import torch
    from torch.nn.functional import normalize

    assert grid.shape[0]==2 and grid.shape[1]==196
    v=normalize(grid.float(),dim=-1)
    diag=torch.triu_indices(196,196,offset=1,device=v.device)
    affinity=(v@v.transpose(1,2))[:,diag[0],diag[1]]
    maps=[m.flatten(1) for m in objective.profiles(grid.reshape(2,14,14,-1))]
    ranks=[]
    for m in maps:
        sorted_values=m.sort(dim=-1).values.contiguous()
        m=m.contiguous()
        left=torch.searchsorted(sorted_values,m)
        right=torch.searchsorted(sorted_values,m,right=True)
        ranks.append((left+right).float()/(2*m.shape[-1]))
    return dict(affinity=affinity.cpu().numpy(),edge_magnitude=torch.cat(maps,-1).cpu().numpy(),
                edge_rank=torch.cat(ranks,-1).cpu().numpy())


def distances(left,right):
    return {mode:np.sqrt(np.mean((left[mode].astype(float)-right[mode])**2,axis=-1)).tolist() for mode in MODES}


def model_loader(name):
    import torch
    from torch.nn import functional as F
    from transformers import DINOv3ViTModel, Dinov2WithRegistersModel

    model_type, path = (Dinov2WithRegistersModel,DINO) if name=="v2" else (DINOv3ViTModel,DINO3)
    model,info=model_type.from_pretrained(str(path),local_files_only=True,output_loading_info=True)
    assert all(not info.get(k) for k in ("missing_keys","unexpected_keys","mismatched_keys","error_msgs"))
    model.eval().requires_grad_(False).cuda()
    identity=torch.eye(768,device="cuda")

    @torch.inference_mode()
    def encode(current):
        if name=="v2":
            return descriptors(teacher_grid(model,current,identity))
        rgb=np.stack([current.image,current.wrist_image])
        assert rgb.shape==(2,256,256,3) and rgb.dtype==np.uint8
        rgb=torch.from_numpy(rgb).permute(0,3,1,2).cuda().float()/255
        rgb=F.interpolate(rgb,(448,448),mode="bilinear",align_corners=False)
        rgb=(rgb-rgb.new_tensor([.485,.456,.406])[None,:,None,None])/rgb.new_tensor([.229,.224,.225])[None,:,None,None]
        tokens=model(pixel_values=rgb).last_hidden_state[:,1+model.config.num_register_tokens:]
        assert tokens.shape==(2,784,768)
        pooled=F.interpolate(tokens.transpose(1,2).reshape(2,768,28,28),(14,14),mode="area")
        grid=F.layer_norm(pooled.flatten(2).transpose(1,2),(768,))
        return descriptors(F.normalize(grid-grid.mean(dim=1,keepdim=True),dim=-1))

    return encode


def clean_observations(p):
    from v6.data import Windows
    from wrappers.models import CurrentObservation

    data=Windows("validation")
    episodes={r["episode_index"]:r for r in data.episodes}
    assert set(episodes)=={r["episode"] for r in p["held"]}
    for spec in p["held"]:
        episode=spec["episode"]
        e=episodes[episode]
        assert e["split"]=="validation" and e["task_index"]==spec["task"]
        table,rgb=data.episode(episode)
        points=(spec["frame"],spec["frame"]+2,spec["frame"]+24)
        obs = [CurrentObservation(rgb["image"][i].copy(),rgb["wrist_image"][i].copy(),
                    np.asarray(table.iloc[i]["observation.state"],dtype=np.float32).copy(),e["instruction"]) for i in points]
        yield spec,obs


def run(name):
    import torch
    from v33.evaluate import array_hash
    from wrappers.models import CurrentObservation

    allocation()
    assert "H100" in torch.cuda.get_device_name().upper()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    p=checked()
    encode=model_loader(name)
    encoded={}
    for key,r in p["frames"].items():
        file=r["path"]
        assert sha(file)==r["sha256"]
        with np.load(file,allow_pickle=False) as z:
            current=CurrentObservation(z["image"],z["wrist_image"],z["proprio"],str(z["instruction"].item()))
        assert current.instruction==r["guard"]["instruction"]
        assert [array_hash(v) for v in (current.image,current.wrist_image,current.proprio)]==[
            r["guard"][k] for k in ("image_sha256","wrist_sha256","proprio_sha256")]
        encoded[key]=encode(current)
        if len(encoded)%35==0:
            print("SPATIAL_TEACHER_ARCHIVED",name,len(encoded),flush=True)
    pairs={}
    for key,r in p["pairs"].items():
        pair,other=encoded[r["anchor"]],encoded[r["other"]]
        same=distances(encoded[key],pair)
        for i,k in enumerate(("image_sha256","wrist_sha256")):
            if p["frames"][key]["guard"][k]==p["frames"][r["anchor"]]["guard"][k]:
                assert all(same[mode][i]==0. for mode in MODES)
        pairs[key]=dict(same=same,other=distances(encoded[key],other),clean=distances(pair,other))
    held=[]
    for r,obs in clean_observations(p):
        a,b,c=map(encode,obs)
        motion=np.stack([v.proprio for v in obs]).astype(float)
        held.append(dict(**r,near=distances(a,b),far=distances(a,c),pose_near=float(np.linalg.norm(motion[1]-motion[0])),
                         pose_far=float(np.linalg.norm(motion[2]-motion[0]))))
        if len(held)%20==0:
            print("SPATIAL_TEACHER_CLEAN",name,len(held),flush=True)
    out=BASE/f"GPU_{os.environ['SLURM_JOB_ID']}"
    out.mkdir()
    write(out/"completed.json",dict(utc=now(),teacher=name,plan=p["identity_sha256"],records=len(encoded),
                                   pairs=pairs,held=held,policy_updates=0,new_rollouts=0))


def task_interval(delta,task):
    groups=np.array([delta[task==t].mean() for t in sorted(set(task))])
    resample=np.random.default_rng(332).integers(len(groups),size=(10000,len(groups)))
    return np.quantile(groups[resample].mean(1),(.025,.975)).tolist()


def audit(v2,v3):
    p=checked(); evidence={}; all_records={}
    for name,job in zip(TEACHERS,(v2,v3),strict=True):
        slurm_done(job)
        file=BASE/f"GPU_{job}/completed.json"
        r=read(file)
        assert r["teacher"]==name and r["plan"]==p["identity_sha256"] and r["records"]==140
        assert r["policy_updates"]==r["new_rollouts"]==0
        assert set(r["pairs"])==set(p["pairs"])
        assert [{k:q[k] for k in ("episode","task","frame")} for q in r["held"]]==p["held"]
        all_records[name]=r; evidence[str(file)]=sha(file)
    groups=("Background Textures","Light Conditions","Sensor Noise")
    summary={}
    for group in groups:
        cases=[case for case,r in p["pairs"].items() if r["category"]==group]
        assert len(cases)==40
        tasks=np.array([p["pairs"][key]["task"] for key in cases])
        summary[group]={}
        for mode in MODES:
            tables={}; ratios={}
            for teacher in TEACHERS:
                values=np.array([[all_records[teacher]["pairs"][case][k][mode] for k in ("same","other","clean")]
                                 for case in cases])
                assert values.shape==(40,3,2) and np.isfinite(values).all() and (values[:,2]>1e-7).all()
                ratios[teacher]=values[:,0]/values[:,2]
                tables[teacher]=dict(ratio_median=np.median(ratios[teacher],axis=0).tolist(),
                                     same_rms_median=np.median(values[:,0],axis=0).tolist(),
                                     distinct_clean_rms_median=np.median(values[:,2],axis=0).tolist(),
                                     closer_to_same=(values[:,0]<values[:,1]).sum(0).tolist())
            delta=ratios["v3"]-ratios["v2"]
            summary[group][mode]=dict(**tables,
                                      v3_minus_v2_task_interval=[task_interval(delta[:,i],tasks) for i in (0,1)])
    clean={}
    for name,r in all_records.items():
        clean[name]={}
        keep=np.array([q["pose_far"]>q["pose_near"]+0.01 for q in r["held"]])
        for mode in MODES:
            near,far=(np.asarray([q[k][mode] for q in r["held"]]) for k in ("near","far"))
            clean[name][mode]=dict(episodes=int(keep.sum()),near_smaller=(near[keep]<far[keep]).sum(0).tolist(),
                                   median_near=np.median(near[keep],axis=0).tolist(),median_far=np.median(far[keep],axis=0).tolist())
    dst=BASE/"verified.json"; assert not dst.exists()
    write(dst,dict(utc=now(),plan=p["identity_sha256"],cases=120,clean_held_episodes=71,summary=summary,
                   clean_temporal=clean,sources=evidence,no_fit=True,no_new_rollouts=True))
    print(summary,clean,flush=True)


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("freeze","run","audit"))
    cli.add_argument("extra",nargs="*")
    a=cli.parse_args()
    {"freeze":freeze,"run":run,"audit":audit}[a.stage](*a.extra)
