"""Read the next stable grasp's location at a fixed lead from original clean pixels."""
from argparse import ArgumentParser
from pathlib import Path
import os

import numpy as np

from v33.common import allocation,digest,now,sha,write
from v150_clean_demo_physics.range_h5 import RangeFile
from v182_joint_object_localization.probe import predict,ridge,weight_by_episode
from v227_clean_metric_geometry.depth import read
from v309_clean_fixture_label_pool.labels import slurm
from v311_fixture_stage_visual_readout import readout
from v314_fixture_shape_ood_transfer.transfer import design
from v318_original_grasp_events import labels

BASE=Path(__file__).resolve().parent
PLAN=BASE/"plan.json"
PARENT=BASE.parent/"v319_grasp_projection_coverage/verified.json"
LEAD=16
ARMS=("proprio_time","memory","dino")


def freeze():
    assert not PLAN.exists()
    src=read(PARENT)
    assert src["only_original_clean"] and src["in_frame_is_geometric_not_visibility"] and src["no_training_or_rollouts"]
    p=labels.checked()
    rt=readout.checked()
    tasks={}
    for t,item in p["tasks"].items():
        records={}
        for x in src["rows"]:
            if str(x["task"])==t and x["lead"]==LEAD and any(g["in_frame"] for g in x["views"]):
                q=records.setdefault(x["episode"],[])
                q.append(x)
        # The first reachable registered grasp per episode. Keep whole episodes in one partition.
        samples=sorted((min(r,key=lambda a:a["frame"]) for r in records.values()),key=lambda a:a["episode"])
        tasks[t]=dict(url=item["url"],samples=samples)
    files=(PARENT,labels.PLAN,readout.PLAN,Path(__file__),BASE/"COLLECT_CPU.sbatch",BASE/"FEATURE_GPU.sbatch",BASE/"AUDIT_CPU.sbatch")
    plan=dict(utc=now(),only_original_clean=True,one_frame_per_episode=True,lead_frames=LEAD,
              point=rt["baseline"],checkpoint_plan=rt["checkpoint_plan"],tasks=tasks,
              source_sha256={str(f):sha(f) for f in files},no_policy_updates=True,no_new_policy_runs=True,
              scope="first geometrically in-frame registered future contact, 128 raw views, heldout episode localization")
    plan["identity_sha256"]=digest(plan)
    write(PLAN,plan)


def checked():
    p=read(PLAN)
    assert p["identity_sha256"]==digest({k:v for k,v in p.items() if k!="identity_sha256"})
    assert all(sha(f)==h for f,h in p["source_sha256"].items())
    return p


def collect(task):
    import h5py

    assert os.environ.get("CUDA_VISIBLE_DEVICES")==""
    if not PLAN.is_file():
        # Only array task 0 constructs the shared immutable plan.
        if task==0:
            freeze()
        else:
            import time
            for _ in range(60):
                if PLAN.is_file():
                    break
                time.sleep(1)
    p=checked()
    item=p["tasks"][str(task)]
    out=BASE/f"CPU_{os.environ['SLURM_JOB_ID']}_t{task}"
    out.mkdir()
    frames=[]
    with RangeFile(item["url"],byte_limit=160*1024**2) as stream,h5py.File(stream,"r") as file:
        for row in item["samples"]:
            group=file["data"][row["raw_demo"]]; f=row["frame"]
            rgb=np.stack([group[f"obs/{k}"][f][::-1,::-1] for k in ("agentview_rgb","eye_in_hand_rgb")])
            prop=np.stack([np.r_[group["obs/ee_states"][i],group["obs/gripper_states"][i]]
                           for i in (f,max(0,f-8))]).astype(np.float32)
            assert rgb.shape==(2,128,128,3) and rgb.dtype==np.uint8 and np.isfinite(prop).all()
            frames.append((rgb,prop[0],prop[1]))
        downloaded=stream.downloaded
    data=out/"archive.npz"
    rgb,now_state,past=(np.stack(k) for k in zip(*frames,strict=True)) if frames else (
        np.empty((0,2,128,128,3),np.uint8),np.empty((0,8),np.float32),np.empty((0,8),np.float32))
    np.savez_compressed(data,rgb=rgb,states=now_state,past=past)
    write(out/"completed.json",dict(utc=now(),task=task,plan=p["identity_sha256"],samples=len(frames),
              archive=str(data),archive_sha256=sha(data),bytes_downloaded=downloaded))
    print("ORIGINAL_CONTACT_WINDOWS",task,len(frames),flush=True)


def extract(part,parent):
    import torch
    from torch.nn import functional as F
    from transformers import Dinov2WithRegistersModel
    from wrappers.models import CurrentObservation
    from v66_arps.state import current_camera_tokens
    from v92_checkpoint_io.checkpoint import load
    from v124_future_noise_medoid import screen
    from v157_clean_carried_regions.probe import assert_reader
    from v246_pregrasp_target_localization import recover_and_compare as enc
    from v315_raw_camera_probe_recovery.extract import teacher_grid
    from v316_frozen_fixture_probe_integrity.run import FrozenCheckpointFingerprint

    allocation()
    assert "H100" in torch.cuda.get_device_name().upper()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    p=checked(); receipt=slurm(parent)
    assert set(receipt)==set(range(10))
    output=BASE/f"GPU_{os.environ['SLURM_JOB_ID']}_p{part}"
    output.mkdir()
    rt=screen.restore(output/"runtime",screen.checked())
    point=p["point"]; fingerprint=FrozenCheckpointFingerprint()
    assert load(point["receipt"],rt,read(p["checkpoint_plan"]))["step"]==10000 and fingerprint(rt.model)==point["fingerprint"]
    assert rt.teacher is None
    rt.model.eval().requires_grad_(False)
    dino,info=Dinov2WithRegistersModel.from_pretrained(str(enc.DINO),local_files_only=True,output_loading_info=True)
    assert all(not info.get(k) for k in ("missing_keys","unexpected_keys","mismatched_keys","error_msgs"))
    dino=dino.eval().requires_grad_(False).cuda()
    proj=torch.randn((2048,32),generator=torch.Generator().manual_seed(26501)).cuda()/32**.5
    dp=torch.randn((768,64),generator=torch.Generator().manual_seed(24601)).cuda()/8
    dq=torch.randn((64,32),generator=torch.Generator().manual_seed(26502)).cuda()/32**.5
    corpus={r["episode_index"]:r["instruction"] for r in read(labels.SPLIT)["episodes"]}

    def pooled(value):
        return F.adaptive_avg_pool2d(value.reshape(2,14,14,32).permute(0,3,1,2),(4,4)).reshape(2,-1).cpu().tolist()

    results={}
    with torch.no_grad():
        for task in range(part,10,2):
            rows=[]
            data=read(BASE/f"CPU_{receipt[task]}_t{task}/completed.json")
            r=p["tasks"][str(task)]["samples"]
            assert data["plan"]==p["identity_sha256"] and data["samples"]==len(r) and sha(data["archive"])==data["archive_sha256"]
            with np.load(data["archive"],allow_pickle=False) as a:
                rgb,robot,past=(a[k] for k in ("rgb","states","past"))
                x=design(robot,past,[v["frame"] for v in r]) if r else []
                for i,v in enumerate(r):
                    obs=CurrentObservation(rgb[i,0],rgb[i,1],robot[i],corpus[v["episode"]])
                    seed=320000+2000*v["episode"]+v["frame"]
                    h,meta=rt.action_conditioning_pass(obs,seed)
                    assert meta["camera_order"]==["external","wrist"] and not meta["GT_future_in_condition"]
                    mem=rt.memories(h,obs)[0]
                    if i==0:
                        assert_reader(rt,{"current":obs},seed,mem)
                    native=F.layer_norm(current_camera_tokens(mem).float(),(2048,))@proj
                    d=teacher_grid(dino,obs,dp)@dq
                    rows.append(dict(sample=v,proprio_time=x[i].tolist(),memory=pooled(native),dino=pooled(d)))
            results[str(task)]=rows
            print("FROZEN_CONTACT_WINDOWS",task,len(rows),flush=True)
    assert fingerprint(rt.model)==point["fingerprint"] and len(fingerprint.parameters)==336
    write(output/"completed.json",dict(utc=now(),part=part,plan=p["identity_sha256"],tasks=results,policy_updates=0,
                                       action_reader_exact=True))


def audit(parent):
    p=checked(); jobs=slurm(parent)
    assert set(jobs)=={0,1}
    status={}
    prototypes={}
    for part,job in jobs.items():
        src=BASE/f"GPU_{job}_p{part}/completed.json";info=read(src)
        assert info["plan"]==p["identity_sha256"] and info["policy_updates"]==0 and info["action_reader_exact"]
        assert {int(t) for t in info["tasks"]}==set(range(part,10,2))
        status[str(src)]=sha(src)
        for t,rows in info["tasks"].items():
            assert [r["sample"] for r in rows]==p["tasks"][t]["samples"]
            prototypes[t]=rows
    scored={}
    for t,rows in prototypes.items():
        scored[t]={}
        for v,name in enumerate(labels.VIEWS):
            eligible=[r for r in rows if r["sample"]["views"][v]["in_frame"]]
            train,valid=([r for r in eligible if r["sample"]["split"]==s] for s in ("train","validation"))
            es=np.array([r["sample"]["episode"] for r in train])
            held=np.array([r["sample"]["episode"] for r in valid])
            assert not set(es)&set(held) and len(es)==len(set(es)) and len(held)==len(set(held))
            outcome=dict(train=len(es),validation=len(held),metrics=None)
            if len(es)>=5 and len(held)>=2:
                def matrix(rows,arm):
                    x=np.asarray([r["proprio_time"] for r in rows])
                    return x if arm==ARMS[0] else np.c_[x,[r[arm][v] for r in rows]]
                def target(rows):
                    return np.asarray([r["sample"]["views"][v]["pixel_128"] for r in rows])/128
                measured={}
                for a in ARMS:
                    model=ridge(matrix(train,a),target(train),weight_by_episode(es),.7)
                    pred=predict(matrix(valid,a),model).clip(0,1)
                    measured[a]=np.linalg.norm((pred-target(valid))*128,axis=-1)
                draws=np.random.default_rng(320).integers(0,len(held),(10000,len(held)))
                outcome["metrics"]={a:dict(px_mae=float(x.mean()),delta95=np.quantile((x-measured[ARMS[0]])[draws].mean(1),[.025,.975]).tolist())
                                    for a,x in measured.items()}
                outcome["held_px"]={a:dict(zip(map(str,held),x.tolist(),strict=True)) for a,x in measured.items()}
            scored[t][name]=outcome
    write(BASE/"verified.json",dict(utc=now(),record=p["identity_sha256"],sources=status,per_task=scored,fit_clean_only=True,
                                   no_new_policy_updates=True,no_new_rollouts=True))
    print({t:{v:{k:x[k] for k in ("train","validation","metrics")} for v,x in arms.items()} for t,arms in scored.items()},flush=True)


if __name__=="__main__":
    g=ArgumentParser(description=__doc__)
    g.add_argument("stage",choices=("collect","extract","audit"))
    g.add_argument("value")
    g.add_argument("parent",nargs="?")
    a=g.parse_args()
    {"collect":lambda:collect(int(a.value)), "extract":lambda:extract(int(a.value),a.parent),
     "audit":lambda:audit(a.value)}[a.stage]()
