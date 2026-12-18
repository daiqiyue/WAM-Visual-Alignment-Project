"""Measure frozen visual information for late clean fixture actions."""
from argparse import ArgumentParser
from collections import Counter
import json
import os
from pathlib import Path

import numpy as np

from v33.common import ROOT, allocation, digest, now, sha, write
from v150_clean_demo_physics.range_h5 import RangeFile
from v227_clean_metric_geometry.depth import read
from v309_clean_fixture_label_pool import labels

BASE=Path(__file__).resolve().parent
PLAN=BASE/"plan.json"
TASKS=(2,8)


def freeze():
    assert not PLAN.exists()
    parent,audit=(labels.BASE/"submission.txt").read_text().splitlines()
    assert set(labels.slurm(parent))==set(range(8))
    from v110_key_selected_evaluation.dispatch_ood import observe
    from v259_gallery_attention import probe as source

    assert observe(audit)==("COMPLETED","0:0")
    proof=labels.BASE/"verified.json"
    p=read(proof)
    l=labels.checked()
    assert p["plan"]==l["identity_sha256"] and p["no_new_training_or_score"]
    metadata={r["episode_index"]:r for r in read(ROOT/"dataset_split_v3.json")["episodes"]}
    tasks={str(t):dict(url=l["tasks"][str(t)]["url"],samples=[]) for t in TASKS}
    for ep in p["rows"]:
        info=metadata[ep["episode"]]
        assert info["split"]==ep["split"]
        buckets=(
            ("before_placement",lambda w:not w["placed"] and not w["closed"]),
            ("placed_open",lambda w:w["post_placement_open"] and not w["approach_witnessed"] and not w["censor_negative"]),
            ("closing",lambda w:w["post_placement_open"] and w["approach_witnessed"]),
            ("closed",lambda w:w["placed"] and w["closed"]))
        for stage,fn in buckets:
            choices=[w for w in ep["rows"] if fn(w)]
            if choices:
                tasks[str(ep["task"])]["samples"].append(dict(**choices[len(choices)//2],stage=stage,raw_demo=ep["raw_demo"],
                    episode=ep["episode"],split=ep["split"],instruction=info["instruction"]))
    assert sum(len({x["episode"] for x in r["samples"]}) for r in tasks.values())==69
    for task in tasks.values():
        assert all({r["stage"] for r in task["samples"] if r["split"]==s} >= {"closing","closed"} for s in ("train","validation"))
    baseline=source.checked()
    files=(Path(__file__),BASE/"COLLECT_CPU.sbatch",BASE/"FEATURE_GPU.sbatch",BASE/"AUDIT_CPU.sbatch",proof,labels.PLAN,
           source.PLAN,Path(source.__file__),ROOT/"phase1/scripts/run_diagnostic.py",ROOT/"dataset_split_v3.json")
    lock=dict(utc=now(),tasks=tasks,baseline=baseline["source_checkpoint"],checkpoint_plan=baseline["checkpoint_plan"],
              clean_fit_only=True,plus_data_used=False,no_policy_updates=True,orientation="original source RGB rotated 180 degrees as deployment",
              targets=("pending binary","current normalized gap","within-16-step closing on placed-open windows"),
              selection="middle available original frame in each of four predeclared stage groups; one per episode per group",
              fit_ridge_penalty=.7,sources={str(f):sha(f) for f in files})
    lock["identity_sha256"]=digest(lock)
    write(PLAN,lock)


def checked():
    p=read(PLAN)
    assert p["identity_sha256"]==digest({k:v for k,v in p.items() if k!="identity_sha256"})
    assert p["clean_fit_only"] and not p["plus_data_used"] and all(sha(f)==h for f,h in p["sources"].items())
    return p


def collect(task):
    import h5py

    p=checked()
    spec=p["tasks"][str(task)]
    out=BASE/f"CPU_{os.environ['SLURM_JOB_ID']}_t{task}"
    out.mkdir()
    images,wrists,states,past=[],[],[],[]
    with RangeFile(spec["url"],byte_limit=400*1024**2) as connection,h5py.File(connection,"r") as archive:
        for n,r in enumerate(spec["samples"],1):
            f=r["raw_frame"]
            group=archive["data"][r["raw_demo"]]
            assert f>=8
            img,wrist=(np.ascontiguousarray(group[f"obs/{field}"][f][::-1,::-1])
                       for field in ("agentview_rgb","eye_in_hand_rgb"))
            assert img.shape==wrist.shape and img.ndim==3 and img.dtype==wrist.dtype==np.uint8
            images.append(img); wrists.append(wrist)
            def proprio(i):
                return np.concatenate((group["obs/ee_states"][i],group["obs/gripper_states"][i])).astype(np.float32)
            states.append(proprio(f)); past.append(proprio(f-8))
            if n%20==0:
                print("ORIGINAL_RGB",task,n,connection.downloaded,flush=True)
        total=connection.downloaded
    archive_path=out/"clean_frames.npz"
    np.savez_compressed(archive_path,images=np.stack(images),wrists=np.stack(wrists),states=np.stack(states),past=np.stack(past))
    write(out/"completed.json",dict(utc=now(),plan=p["identity_sha256"],task=task,raw_bytes=total,
          archive=str(archive_path),archive_sha256=sha(archive_path),sample_count=len(states),policy_updates=0))


def extract(task,parent):
    import torch
    from torch.nn import functional as F
    from transformers import Dinov2WithRegistersModel
    from wrappers.models import CurrentObservation
    from v66_arps.state import current_camera_tokens
    from v67_arps.utils import fingerprint
    from v92_checkpoint_io.checkpoint import load
    from v124_future_noise_medoid import screen
    from v128_clean_motion_prior.retrieval import pose, motion
    from v157_clean_carried_regions.probe import assert_reader
    from v246_pregrasp_target_localization import recover_and_compare as enc

    allocation()
    assert "H100" in torch.cuda.get_device_name().upper()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    p=checked()
    spec=p["tasks"][str(task)]
    job=labels.slurm(parent)[task]
    proof=BASE/f"CPU_{job}_t{task}/completed.json"
    raw=read(proof)
    assert raw["plan"]==p["identity_sha256"] and raw["sample_count"]==len(spec["samples"])
    assert sha(raw["archive"])==raw["archive_sha256"]
    out=BASE/f"GPU_{os.environ['SLURM_JOB_ID']}_t{task}"
    out.mkdir()
    point=p["baseline"]
    rt=screen.restore(out/"runtime",screen.checked())
    assert load(point["receipt"],rt,read(p["checkpoint_plan"]))["step"]==10000
    assert fingerprint(rt.model)==point["fingerprint"] and rt.teacher is None
    rt.model.eval().requires_grad_(False)
    teacher,info=Dinov2WithRegistersModel.from_pretrained(str(enc.DINO),local_files_only=True,output_loading_info=True)
    assert not any(info.get(k) for k in ("missing_keys","unexpected_keys","mismatched_keys","error_msgs"))
    teacher=teacher.eval().requires_grad_(False).cuda()
    native_p=torch.randn((2048,32),generator=torch.Generator().manual_seed(26501)).cuda()/32**.5
    dino_p=torch.randn((768,64),generator=torch.Generator().manual_seed(24601)).cuda()/8
    dino_q=torch.randn((64,32),generator=torch.Generator().manual_seed(26502)).cuda()/32**.5

    def reduce(z):
        return z.reshape(2,2,7,2,7,32).mean(dim=(2,4)).reshape(-1).cpu().tolist()

    rows=[]
    with np.load(raw["archive"],allow_pickle=False) as data,torch.no_grad():
        img,wrist,robot,past=(data[k] for k in ("images","wrists","states","past"))
        for i,r in enumerate(spec["samples"]):
            current=CurrentObservation(img[i],wrist[i],robot[i],r["instruction"])
            seed=311000+2000*r["episode"]+r["raw_frame"]
            hidden,meta=rt.action_conditioning_pass(current,seed)
            assert meta["camera_order"]==["external","wrist"] and not meta["GT_future_in_condition"]
            memory=rt.memories(hidden,current)[0]
            if i==0:
                assert_reader(rt,{"current":current},seed,memory)
            video=F.layer_norm(current_camera_tokens(memory).reshape(2,14,14,2048).float(),(2048,))@native_p
            dino=enc.teacher_grid(teacher,current,dino_p)@dino_q
            context=np.r_[pose(robot[i:i+1])[0],motion(robot[i:i+1],past[i:i+1])[0]]
            rows.append(dict(sample=r,proprio=context.tolist(),memory=reduce(video),dino=reduce(dino)))
            if (i+1)%20==0:
                print("FROZEN_FIXTURE_FEATURES",task,i+1,flush=True)
    assert fingerprint(rt.model)==point["fingerprint"]
    write(out/"completed.json",dict(utc=now(),plan=p["identity_sha256"],task=task,
                         exact_action_reader=True,zero_policy_updates=True,source_sha256=sha(proof),rows=rows))


def audit(parent):
    from v182_joint_object_localization.probe import predict,ridge,weight_by_episode

    p=checked()
    jobs=labels.slurm(parent)
    assert set(jobs)==set(TASKS)
    results={}
    tasks=("pending","gap","closing")
    for t,job in jobs.items():
        a=read(BASE/f"GPU_{job}_t{t}/completed.json")
        rows=a["rows"]
        assert [r["sample"] for r in rows]==p["tasks"][str(t)]["samples"]
        assert a["plan"]==p["identity_sha256"] and a["zero_policy_updates"] and a["exact_action_reader"]
        stats={}
        for name in tasks:
            scope=[r for r in rows if name!="closing" or
                   (r["sample"]["post_placement_open"] and not r["sample"]["censor_negative"])]
            train,val=([r for r in scope if r["sample"]["split"]==s] for s in ("train","validation"))
            eid,vid=(np.array([r["sample"]["episode"] for r in x]) for x in (train,val))
            assert not set(eid)&set(vid)
            key={"pending":"post_placement_open","gap":"current_gap","closing":"approach_witnessed"}[name]
            y,truth=(np.asarray([r["sample"][key] for r in x],dtype=float) for x in (train,val))
            if name!="gap":
                assert set(y)==set(truth)=={0,1}
            groups=np.unique(vid)
            values={}
            def x(rows,kind):
                times=np.array([r["sample"]["raw_frame"] for r in rows])/520
                base=np.c_[times,times**2,times**3,np.asarray([r["proprio"] for r in rows])]
                return base if kind=="proprio_time" else np.c_[base,np.asarray([r[kind] for r in rows])]
            for kind in ("proprio_time","memory","dino"):
                fitted=ridge(x(train,kind),y[:,None],weight_by_episode(eid),p["fit_ridge_penalty"])
                est=predict(x(val,kind),fitted)[:,0].clip(0,1)
                error=np.abs(est-truth) if name=="gap" else (est-truth)**2
                values[kind]=np.array([error[vid==e].mean() for e in groups])
            draws=np.random.default_rng(311).integers(0,len(groups),(10000,len(groups)))
            stats[name]=dict(train_episodes=len(set(eid)),validation_episodes=len(groups),validation_windows=len(val),
                metrics={k:dict(loss=float(v.mean()),gain_interval=np.quantile((v-values["proprio_time"])[draws].mean(1),[.025,.975]).tolist())
                         for k,v in values.items()})
        results[str(t)]=stats
    write(BASE/"verified.json",dict(utc=now(),plan=p["identity_sha256"],results=results,policy_updates=0,new_rollouts=0))
    print(results,flush=True)


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("freeze","collect","extract","audit"))
    cli.add_argument("task",nargs="?")
    cli.add_argument("parent",nargs="?")
    a=cli.parse_args()
    {"freeze":freeze,"collect":lambda:collect(int(a.task)),"extract":lambda:extract(int(a.task),a.parent),
     "audit":lambda:audit(a.task)}[a.stage]()
