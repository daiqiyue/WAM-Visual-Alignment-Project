"""Measure frozen native/DINO representation transfer on fixed archived Plus frames."""
from argparse import ArgumentParser
from pathlib import Path
import os
import sys
from unittest.mock import patch

import numpy as np

from v33.common import ROOT, allocation, digest, now, sha, write
from v182_joint_object_localization.probe import predict,ridge,weight_by_episode
from v227_clean_metric_geometry.depth import read
from v265_clean_fixture_stage import mine
from v309_clean_fixture_label_pool.labels import slurm
from v311_fixture_stage_visual_readout import readout
from v313_fixture_shape_readout.probe import cell_histogram
from v314_fixture_shape_ood_transfer import transfer as archived

BASE=Path(__file__).resolve().parent
PLAN=BASE/"plan.json"
ARMS=("proprio_time","memory","dino","shape_resize128")
TASKS=(3,9)


def freeze():
    assert not PLAN.exists()
    source=archived.checked()
    old=archived.BASE/"verified.json"
    old_results=read(old)
    assert old_results["fit_clean_only"] and old_results["new_policy_scores"]==0
    assert old_results["plan"]==source["identity_sha256"] and old_results["cases"]==28
    storage=readout.checked()
    record=readout.BASE/"verified.json"
    assert read(record)["policy_updates"]==read(record)["new_rollouts"]==0
    completed=slurm("7231355")
    train={}
    paths=[Path(__file__),BASE/"STATE_CPU.sbatch",BASE/"GPU.sbatch",BASE/"AUDIT_CPU.sbatch",
           old,archived.PLAN,readout.PLAN,record,Path(archived.__file__),Path(readout.__file__),
           ROOT/"alignment/v315_raw_camera_probe_recovery/extract.py",ROOT/"alignment/v316_frozen_fixture_probe_integrity/run.py",
           ROOT/"alignment/v313_fixture_shape_readout/probe.py"]
    for dev,raw in archived.BRIDGE.items():
        f=readout.BASE/f"GPU_{completed[raw]}_t{raw}/completed.json"
        d=read(f)
        assert d["plan"]==storage["identity_sha256"] and d["exact_action_reader"] and d["zero_policy_updates"]
        train[str(dev)]=str(f);paths.append(f)
    p=dict(utc=now(),prior=str(old),source_plan=source["identity_sha256"],train_features=train,
           native_point=storage["baseline"],native_plan=storage["checkpoint_plan"],
           targets=["pending Brier","gap MAE"],n_samples=sum(len(r["frames"]) for r in old_results["rows"]),
           no_plus_fitting=True,recompress=False,paired_rgb_resize="both archived views 192 to 128 with fixed BOX; raw fit already 128",
           archived_cases=[e["reference"]["case_id"] for e in source["rows"]],
           no_new_policy_rollouts=True,sources={str(x):sha(x) for x in paths})
    assert p["n_samples"]==674
    p["identity_sha256"]=digest(p)
    write(PLAN,p)


def checked():
    p=read(PLAN)
    assert p["identity_sha256"]==digest({k:v for k,v in p.items() if k!="identity_sha256"})
    assert all(sha(f)==h for f,h in p["sources"].items())
    return p


def collect(i):
    from simulator_logging import prepare_simulator_logging

    assert os.environ.get("CUDA_VISIBLE_DEVICES")==""
    p=checked()
    prior=read(p["prior"])
    source=archived.checked()
    old={r["case_id"]:r for r in prior["rows"]}
    f=readout.checked()
    out=BASE/f"CPU_{os.environ['SLURM_JOB_ID']}_{i}"
    out.mkdir()
    os.environ["LIBERO_CONFIG_PATH"]=str(ROOT/"phase1/configs/libero")
    sys.path.insert(0,str(mine.VENDOR))
    prepare_simulator_logging(out)
    fitted={t:archived.train(f["tasks"][str(raw)]["samples"],source["fit_data"][str(raw)])
            for t,raw in archived.BRIDGE.items()}
    design=archived.design
    rows=[]
    for entry in source["rows"][i::4]:
        features=[]
        def capture(state,previous,frames):
            x=design(state,previous,frames)
            features.append(dict(state=state.tolist(),base=x.tolist()))
            return x
        with patch.object(archived,"design",capture):
            result=archived.replay(entry,fitted[entry["reference"]["task_index"]])
        r=old[result["case_id"]]
        assert result["frames"]==r["frames"] and result["truth"]==r["truth"] and len(features)==1
        np.testing.assert_allclose(result["baseline"],r["baseline"],rtol=0,atol=1e-12)
        rows.append(dict(result,**features[0]))
        print("ARCHIVED_STATE_MATCHED",result["case_id"],len(r["frames"]),flush=True)
    write(out/"completed.json",dict(utc=now(),plan=p["identity_sha256"],shard=i,rows=rows,policy_updates=0))


def extract(task,parent):
    import imageio.v2 as imageio
    from PIL import Image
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
    p=checked()
    sources={}
    states={}
    jobs=slurm(parent)
    assert set(jobs)==set(range(4))
    for i,j in jobs.items():
        path=BASE/f"CPU_{j}_{i}/completed.json"
        q=read(path)
        assert q["plan"]==p["identity_sha256"] and q["shard"]==i and q["policy_updates"]==0
        assert [r["case_id"] for r in q["rows"]]==p["archived_cases"][i::4]
        assert not states.keys()&{r["case_id"] for r in q["rows"]}
        states.update({r["case_id"]:r for r in q["rows"] if r["task"]==task})
        sources[str(path)]=sha(path)
    entries=[x for x in archived.checked()["rows"] if x["reference"]["task_index"]==task]
    assert len(entries)==len(states)==14
    out=BASE/f"GPU_{os.environ['SLURM_JOB_ID']}_t{task}"
    out.mkdir()
    rt=screen.restore(out/"runtime",screen.checked())
    point=p["native_point"]
    test=FrozenCheckpointFingerprint()
    assert load(point["receipt"],rt,read(p["native_plan"]))["step"]==10000 and test(rt.model)==point["fingerprint"]
    assert rt.teacher is None
    rt.model.eval().requires_grad_(False)
    dino,info=Dinov2WithRegistersModel.from_pretrained(str(enc.DINO),local_files_only=True,output_loading_info=True)
    assert not any(info.get(k) for k in ("missing_keys","unexpected_keys","mismatched_keys","error_msgs"))
    dino=dino.eval().requires_grad_(False).cuda()
    native_p=torch.randn((2048,32),generator=torch.Generator().manual_seed(26501)).cuda()/32**.5
    dino_p=torch.randn((768,64),generator=torch.Generator().manual_seed(24601)).cuda()/8
    dino_q=torch.randn((64,32),generator=torch.Generator().manual_seed(26502)).cuda()/32**.5

    def reduce(z):
        return z.reshape(2,2,7,2,7,32).mean(dim=(2,4)).reshape(-1).cpu().tolist()

    measured=[]
    with torch.no_grad():
        for trial in entries:
            ref=trial["reference"]; s=states[ref["case_id"]]
            lookup={frame:i for i,frame in enumerate(s["frames"])}
            prompt=read(trial["case"]["canonical_start_reference"])["instruction"]
            frames=[]
            with imageio.get_reader(ref["video"],ffmpeg_params=["-threads","1"]) as clip:
                seen=0
                for frame,rgb in enumerate(clip):
                    seen+=1
                    if frame not in lookup:
                        continue
                    i=lookup[frame]
                    assert rgb.shape==(192,384,3) and rgb.dtype==np.uint8
                    views=[np.asarray(Image.fromarray(a).resize((128,128),Image.Resampling.BOX)).copy()
                           for a in np.split(rgb,2,axis=1)]
                    proprio=np.asarray(s["state"][i],dtype=np.float32)
                    current=CurrentObservation(*views,proprio,prompt)
                    seed=ref["policy_seed"]+frame//8
                    features,meta=rt.action_conditioning_pass(current,seed)
                    assert meta["camera_order"]==["external","wrist"] and not meta["GT_future_in_condition"]
                    mem=rt.memories(features,current)[0]
                    if not measured and not frames:
                        assert_reader(rt,{"current":current},seed,mem)
                    video=F.layer_norm(current_camera_tokens(mem).reshape(2,14,14,2048).float(),(2048,))@native_p
                    teacher=teacher_grid(dino,current,dino_p)@dino_q
                    frames.append(dict(frame=frame,base=s["base"][i],memory=reduce(video),dino=reduce(teacher),
                        shape_resize128=cell_histogram(views[0]).tolist(),truth=s["truth"][i]))
                assert seen==ref["steps"]
            assert [r["frame"] for r in frames]==s["frames"]
            measured.append(dict(case_id=s["case_id"],suite=s["suite"],category=s["category"],frames=frames))
            print("ARCHIVED_ENCODER_REPLAY",s["case_id"],len(frames),flush=True)
    assert test(rt.model)==point["fingerprint"] and len(test.parameters)==336
    write(out/"completed.json",dict(utc=now(),task=task,plan=p["identity_sha256"],checkpoint_exact=True,no_updates=True,
        no_new_scores=True,sources=sources,trials=measured))


def audit(parent):
    p=checked()
    jobs=slurm(parent)
    assert set(jobs)==set(TASKS)
    evidence={}
    rows=[]
    scores={}
    readout_plan=readout.checked()
    earlier=read(p["prior"])
    archived_rows={r["case_id"]:r for r in earlier["rows"]}
    for task,job in jobs.items():
        f=BASE/f"GPU_{job}_t{task}/completed.json"
        outcome=read(f)
        assert all(outcome[k] for k in ("checkpoint_exact","no_updates","no_new_scores"))
        assert outcome["plan"]==p["identity_sha256"]
        evidence[str(f)]=sha(f)
        clean=read(p["train_features"][str(task)])
        fit=[x for x in clean["rows"] if x["sample"]["split"]=="train"]
        ids=np.asarray([x["sample"]["episode"] for x in fit])
        assert len(set(ids))==28
        receipt=archived.checked()["fit_data"][str(archived.BRIDGE[task])]
        source=read(receipt)
        assert source["archive_sha256"]==sha(source["archive"])
        cursor=[i for i,x in enumerate(clean["rows"]) if x["sample"]["split"]=="train"]
        assert [x["sample"] for x in clean["rows"]]==readout_plan["tasks"][str(archived.BRIDGE[task])]["samples"]
        tx=np.asarray([x["sample"]["raw_frame"] for x in fit])/520
        x=np.c_[tx,tx**2,tx**3,np.asarray([r["proprio"] for r in fit])]
        y=np.asarray([[r["sample"]["post_placement_open"],r["sample"]["current_gap"]] for r in fit],dtype=float)
        with np.load(source["archive"],allow_pickle=False) as img:
            shapes=np.stack([cell_histogram(k) for k in img["images"][cursor]])
        additions={"memory":np.asarray([r["memory"] for r in fit]),"dino":np.asarray([r["dino"] for r in fit]),
                   "shape_resize128":shapes}
        models={key:ridge(x if key==ARMS[0] else np.c_[x,additions[key]],y,weight_by_episode(ids),.7) for key in ARMS}
        for trial in outcome["trials"]:
            after=trial["frames"]; prev=archived_rows[trial["case_id"]]
            target=np.asarray([r["truth"] for r in after])
            assert [r["frame"] for r in after]==prev["frames"]
            np.testing.assert_array_equal(target,np.asarray(prev["truth"]))
            base=np.asarray([r["base"] for r in after])
            results={arm:predict(base if arm==ARMS[0] else np.c_[base,[x[arm] for x in after]],models[arm]).clip(0,1)
                     for arm in ARMS}
            np.testing.assert_allclose(results[ARMS[0]],prev["baseline"],atol=1e-9,rtol=0)
            metrics={}
            for arm,estimate in results.items():
                dx=estimate-target; false=(target[:,0]==0)&(estimate[:,0]>=.5)
                metrics[arm]=dict(values=[float(np.square(dx[:,0]).mean()),float(np.abs(dx[:,1]).mean())],
                    negative_windows=int((target[:,0]==0).sum()),false_trigger_windows=int(false.sum()))
            rows.append(dict(task=task,case_id=trial["case_id"],suite=trial["suite"],category=trial["category"],
                             windows=len(after),metrics=metrics))
        task_trials=[r for r in rows if r["task"]==task]
        res={}
        for label in ("Clean","OOD","Light Conditions","Background Textures","Sensor Noise"):
            group=[r for r in task_trials if r["category"]==label or (label=="OOD" and r["suite"]=="plus")]
            errors=np.asarray([[r["metrics"][a]["values"] for a in ARMS] for r in group])
            ci={}
            if len(group)>2:
                draws=np.random.default_rng(317).integers(0,len(group),(10000,len(group)))
                ci={arm:np.quantile((errors[:,i]-errors[:,0])[draws].mean(1),(.025,.975),axis=0).T.tolist()
                    for i,arm in enumerate(ARMS[1:],1)}
            res[label]=dict(cases=len(group),windows=sum(r["windows"] for r in group),
              values={arm:errors[:,i].mean(0).tolist() for i,arm in enumerate(ARMS)},delta95=ci,
              false={a:sum(r["metrics"][a]["false_trigger_windows"] for r in group) for a in ARMS})
        scores[str(task)]=res
    assert set(r["case_id"] for r in rows)==set(p["archived_cases"]) and len(rows)==28
    assert sum(r["windows"] for r in rows)==p["n_samples"]
    write(BASE/"verified.json",dict(utc=now(),plan=p["identity_sha256"],fit_clean_only=True,new_policy_updates=0,
       new_policy_scores=0,target_order=p["targets"],same_baseline_and_physics=True,evidence=evidence,results=scores,rows=rows))
    print(scores,flush=True)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("freeze","state","extract","audit"))
    parser.add_argument("value",nargs="?")
    parser.add_argument("parent",nargs="?")
    a=parser.parse_args()
    {"freeze":freeze,"state":lambda:collect(int(a.value)),"extract":lambda:extract(int(a.value),a.parent),
     "audit":lambda:audit(a.value)}[a.stage]()
