"""Screen frozen DINO-to-action attention on original held-out clean observations."""

from argparse import ArgumentParser
from collections import defaultdict
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from v33.common import ROOT, allocation, digest, now, sha, write
from v33.evaluate import array_hash
from v166_clean_object_motion_readout.probe import slurm_done
from v182_joint_object_localization.probe import predict, visual_design
from v227_clean_metric_geometry.depth import read
from v246_pregrasp_target_localization import recover_and_compare as encoder
from v248_wrist_target_residual.qualify import TEACHER_JOB
from v249_background_target_localization import diagnose as probes
from .bias import offsets, wrist_bias


BASE=Path(__file__).resolve().parent
PLAN=BASE/"plan.json"
NATIVE=ROOT/"alignment/v216_contact_direct/production/GPU_7214347_matched_native"
ARMS=("native","dino","shifted_dino")


def freeze():
    assert not PLAN.exists()
    original=probes.checked()
    readback=encoder.BASE/f"comparison_GPU_{TEACHER_JOB}"
    raw=readback/"train.npz"
    proof=read(readback/"completed.json")
    assert sha(raw)==proof["sources"][str(raw)]
    old=encoder.measure.checked()
    ids=[i for i,r in enumerate(old["rows"]["train"]) if "wrist_image" in r["views"]]
    fit=tuple(np.asarray(x) for x in original["fitted_probes"]["wrist_image"]["dinov2"])
    with np.load(raw,allow_pickle=False) as archive:
        features=archive["dinov2"][ids,1].astype(np.float32)
        teacher=predict(visual_design(features).reshape(-1,192),fit).reshape(-1,196)
    scale=float(np.quantile(np.abs(teacher-teacher.mean(1,keepdims=True)),.9))
    assert len(ids)==321 and scale>0
    val=read(NATIVE/"initial.json")
    conditions=ROOT/"alignment/v248_wrist_target_residual/production/plan.json"
    c=read(conditions)
    assert len(val["action_windows"])==len(c["validation_indices"])==142
    point=original["source_checkpoint"]
    assert c["checkpoint"]==point
    files=(Path(__file__),BASE/"bias.py",BASE/"PROBE_GPU.sbatch",BASE/"AUDIT_CPU.sbatch",probes.PLAN,
           encoder.PLAN,raw,conditions,NATIVE/"initial.json")
    p=dict(utc=now(), original_clean_fit=True, original_clean_evaluation_only=True, spatial_shift=[5,7],
           training_scale=scale, max_pairwise_attention_odds=2., native_reader="current wrist only, eight original action readers",
           teacher_readout=original["fitted_probes"]["wrist_image"]["dinov2"], checkpoint=point,
           checkpoint_plan=original["checkpoint_plan"], validation_indices=c["validation_indices"],
           primary="held-out clean full and first-four physical motion MAE", conditions=ARMS,
           qualifying_ratio=1.03, sources={str(f):sha(f) for f in files})
    p["identity_sha256"]=digest(p)
    write(PLAN,p)
    print(p["identity_sha256"],len(ids),scale,flush=True)


def checked():
    p=read(PLAN)
    assert p["identity_sha256"]==digest({k:v for k,v in p.items() if k!="identity_sha256"})
    assert all(sha(f)==h for f,h in p["sources"].items()) and p["original_clean_evaluation_only"]
    return p


def score_map(model,current,proj,fit):
    features=encoder.teacher_grid(model,current,proj)[1].cpu().numpy().astype(np.float16).astype(np.float32)
    return predict(visual_design(features),fit).ravel()


def run():
    import torch
    from transformers import Dinov2WithRegistersModel
    from v6.data import Windows
    from v67_arps.utils import fingerprint
    from v92_checkpoint_io.checkpoint import load
    from v124_future_noise_medoid import screen
    from v218_proprio_memory_projection.screen import losses

    node=allocation()
    assert "H100" in torch.cuda.get_device_name().upper()
    p=checked()
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    job=os.environ["SLURM_JOB_ID"]
    out=BASE/f"GPU_{job}"
    out.mkdir()
    rt=screen.restore(out/"runtime",screen.checked())
    point=p["checkpoint"]
    assert load(point["receipt"],rt,read(p["checkpoint_plan"]))["step"]==10000 and fingerprint(rt.model)==point["fingerprint"]
    rt.model.eval()
    teacher,report=Dinov2WithRegistersModel.from_pretrained(str(encoder.DINO),local_files_only=True,output_loading_info=True)
    assert all(not report.get(k) for k in ("missing_keys","unexpected_keys","mismatched_keys","error_msgs"))
    teacher.eval().requires_grad_(False).cuda()
    proj=torch.randn(768,64,generator=torch.Generator().manual_seed(24601)).cuda()/8
    fit=tuple(np.asarray(x) for x in p["teacher_readout"])
    data=Windows("validation")
    rows=[]
    with torch.no_grad():
        for index,r in zip(p["validation_indices"],read(NATIVE/"initial.json")["action_windows"],strict=True):
            item=data.get(index)
            current=item["current"]
            assert item["split"]=="validation" and item["key"]==r["key"]
            seed=168000+index
            base=rt.predict_action(current,seed)
            orig=losses(rt,base,item)
            assert tuple(orig)==(r["mae"],r["first_four"])
            if not rows:
                with wrist_bias(rt,torch.zeros(196,device="cuda")):
                    assert np.array_equal(base,rt.predict_action(current,seed))
            torch.cuda.synchronize()
            tick=perf_counter()
            q=score_map(teacher,current,proj,fit)
            torch.cuda.synchronize()
            latency=perf_counter()-tick
            mask=offsets(torch.as_tensor(q,device="cuda",dtype=torch.float32),p["training_scale"])
            wrong=mask.reshape(14,14).roll((5,7),(0,1)).ravel()
            feats={"native":base}
            for condition,weights in (("dino",mask),("shifted_dino",wrong)):
                with wrist_bias(rt,weights) as hook:
                    feats[condition]=rt.predict_action(current,seed)
                assert len(hook)==32 and np.isfinite(feats[condition]).all()
            if not rows:
                assert np.array_equal(base,rt.predict_action(current,seed))
            results={}
            for k,v in feats.items():
                mae,first_four=losses(rt,v,item)
                results[k]=dict(mae=mae,first_four=first_four,physical_max_delta=float(np.abs(v-base).max()),action_hash=array_hash(v))
            rows.append(dict(key=item["key"],episode=item["episode_index"], results=results,teacher_seconds=latency,
                             mask_range=[float(mask.min()),float(mask.max())]))
            if len(rows)%20==0:
                print("CLEAN_DINO_ACTION_WINDOWS",len(rows),flush=True)
    assert fingerprint(rt.model)==point["fingerprint"] and rt.teacher is None and len(rows)==142
    write(out/"completed.json",dict(utc=now(),gpu=job,node=node["NodeList"],plan=p["identity_sha256"],
          policy_updates=0,new_rollouts=0,original_clean_only=True,rows=rows))


def audit(job):
    p=checked()
    slurm_done(job)
    out=BASE/f"GPU_{job}"/"completed.json"
    v=read(out)
    assert v["plan"]==p["identity_sha256"] and v["original_clean_only"] and v["policy_updates"]==v["new_rollouts"]==0
    groups=defaultdict(list)
    for r,source in zip(v["rows"],read(NATIVE/"initial.json")["action_windows"],strict=True):
        assert r["key"]==source["key"] and all(r["results"]["native"][k]==source[k] for k in ("mae","first_four"))
        groups[r["episode"]].append(r)
    assert len(groups)==71
    draws=np.random.default_rng(253).integers(0,len(groups),(10000,len(groups)))
    metrics={}
    for a in ARMS:
        stats={}
        for k in ("mae","first_four"):
            own=np.array([np.mean([r["results"][a][k] for r in rr]) for rr in groups.values()])
            base=np.array([np.mean([r["results"]["native"][k] for r in rr]) for rr in groups.values()])
            stats[k]=dict(mean=float(own.mean()),ratio=float(own.mean()/base.mean()),diff95=np.quantile((own-base)[draws].mean(1),(.025,.975)).tolist())
        metrics[a]=dict(metrics=stats, changed=sum(r["results"][a]["physical_max_delta"]>0 for r in v["rows"]),
                        changed_at_least_1e_3=sum(r["results"][a]["physical_max_delta"]>=.001 for r in v["rows"]))
    admissible=all(m["ratio"]<=p["qualifying_ratio"] for m in metrics["dino"]["metrics"].values())
    path=BASE/"verified.json"
    assert not path.exists()
    write(path,dict(utc=now(),status="completed",source=sha(out),plan=p["identity_sha256"],heldout_episodes=len(groups),
           results=metrics,clean_action_screen_passed=admissible,
           median_dino_online_ms=float(1000*np.median([r["teacher_seconds"] for r in v["rows"]])),scored_rollouts=0))
    print(metrics,flush=True)


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("freeze","run","audit"))
    cli.add_argument("job",nargs="?")
    p=cli.parse_args()
    if p.stage=="freeze": freeze()
    elif p.stage=="run": run()
    else: audit(p.job)
