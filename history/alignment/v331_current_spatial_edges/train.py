"""Train relative spatial structure using original clean LIBERO-10 observations."""

from argparse import ArgumentParser
import json
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np

from v33.common import ROOT, allocation, digest, now, sha, write
from v107_action_key_main.common import assert_training_allowed
from v166_clean_object_motion_readout.probe import slurm_done
from v216_contact_direct.live_readback import json_lines
from v227_clean_metric_geometry.depth import read
from v229_wrist_depth_policy import prepare as baseline
from v246_pregrasp_target_localization.recover_and_compare import DINO, teacher_grid

from . import objective


BASE = Path(__file__).resolve().parent
PLAN = BASE / "plan.json"
BACKGROUND = ROOT / "alignment/v330_current_background_components/verified.json"
SMOKE = 16
MILESTONES = (10750, 12500, 15000)


def prepare():
    assert_training_allowed()
    assert not PLAN.exists()
    source = baseline.checked()
    archive = read(baseline.NATIVE / "completed.json")
    assert archive["arm"] == "matched_native" and archive["point"] == source["control"]
    assert archive["gradient"] is None and archive["original_clean_only"]
    assert archive["coverage"]["unique_episodes"] == 308
    slurm_done("7213078_0")
    records = json_lines(baseline.NATIVE / "updates.jsonl")
    split = ROOT / "dataset_split_v3.json"
    parts = {r["episode_index"]: (r["split"],r["task_index"]) for r in read(split)["episodes"]}
    schedule, calibration = [], {}
    for i,(old, record) in enumerate(zip(source["schedule"],records,strict=True)):
        w = old["window"]
        assert parts[w["episode_index"]]==("train",w["task_index"]) and w["split"]=="train"
        assert old["index"]==baseline.START+i and (old["index"]+1,old["key"])==(record["step"],record["key"])
        schedule.append({key:old[key] for key in ("index","window","key")})
        if i >= 3:
            calibration.setdefault(w["task_index"],schedule[-1])
    assert len(schedule)==5000 and set(calibration)==set(range(10))
    assert len({s["window"]["episode_index"] for s in schedule[3:]})==308
    evidence = read(BACKGROUND)
    assert evidence["measured_pairs"]==80 and evidence["training_updates"]==0
    assert all(group["mean_minus_spatial"]["task_ci95"][0]>0 for group in evidence["summary"].values())
    paths = (Path(__file__),Path(objective.__file__),BASE/"GPU.sbatch",BASE/"AUDIT_CPU.sbatch",split,
             baseline.PLAN,baseline.NATIVE/"completed.json",baseline.NATIVE/"updates.jsonl",
             baseline.NATIVE/"initial.json",Path(archive["point"]["validation"]),BACKGROUND,
             DINO/"config.json",DINO/"model.safetensors")
    record = {key:source[key] for key in ("checkpoint","anchor_plan","control","validation_indices","cases","protocol")}
    record.update(utc=now(),original_clean_only=True,teacher_only_in_loss=True,no_plus_in_fit_or_selection=True,
                  native_784=True,reader_count=8,current_views=["external","wrist"],offsets=objective.OFFSETS,
                  schedule=schedule,calibration=list(calibration.values()),smoke=SMOKE,milestones=MILESTONES,
                  stage="original RGB to frozen registered DINOv2; 14x14 neighborhood difference profiles",
                  coefficient="min(0.20/median,0.50/p95) of clean auxiliary-to-action memory gradient ratio",
                  sources={str(f):sha(f) for f in paths})
    record["identity_sha256"]=digest(record)
    write(PLAN,record)
    print("SPATIAL_PLAN",record["identity_sha256"],len(schedule),flush=True)


def checked():
    p=read(PLAN)
    assert p["identity_sha256"]==digest({k:v for k,v in p.items() if k!="identity_sha256"})
    assert p["original_clean_only"] and p["no_plus_in_fit_or_selection"]
    assert all(sha(f)==h for f,h in p["sources"].items())
    return p


def teacher_model():
    import torch
    from transformers import Dinov2WithRegistersModel

    model, info = Dinov2WithRegistersModel.from_pretrained(str(DINO),local_files_only=True,output_loading_info=True)
    assert all(not info.get(k) for k in ("missing_keys","unexpected_keys","mismatched_keys","error_msgs"))
    model.eval().requires_grad_(False).cuda()
    projection=torch.eye(768,device="cuda")

    @torch.no_grad()
    def targets(current):
        grid=teacher_grid(model,current,projection).reshape(2,14,14,768)
        return objective.profiles(grid)

    return targets


def actor_memory(runtime,item,index):
    from v159_carried_region_alignment.qualify import actor

    incoming = []
    original = runtime.action_loss

    def capture(memories,item):
        incoming.append(tuple(memories))
        return original(memories,item)

    with patch.object(runtime,"action_loss",capture):
        loss, first = actor(runtime,item,index)
    assert len(incoming)==1 and len(incoming[0])==8 and incoming[0][0] is first
    return loss,incoming[0]


def norms(values):
    import torch

    total=torch.zeros((),device="cuda")
    for v in values:
        if v is not None:
            total=total+v.float().square().sum()
    return float(total.sqrt())


def calibrate(runtime,targets,p):
    import torch
    from v6.data import Windows

    data=Windows("train")
    runtime.train_mode()
    ratios=[]
    for r in p["calibration"]:
        item=data.at(r["window"])
        action,memory=actor_memory(runtime,item,r["index"])
        aux,_=objective.spatial_loss(memory,targets(item["current"]))
        g=torch.autograd.grad(action,memory,retain_graph=True)
        h=torch.autograd.grad(aux,memory)
        objective.gradient_support(h)
        ratio=norms(h)/norms(g)
        assert np.isfinite(ratio) and ratio>0
        ratios.append(ratio)
    weight=float(min(.20/np.median(ratios), .50/np.quantile(ratios,.95)))
    assert np.isfinite(weight) and weight>0
    return weight,ratios


def validate(runtime,targets,p,subset=False,action_reference=None):
    import torch
    from v6.data import Windows
    from v218_proprio_memory_projection.screen import losses

    data=Windows("validation")
    runtime.model.eval()
    indices=p["validation_indices"][::14] if subset else p["validation_indices"]
    if action_reference is not None:
        assert len(action_reference)==len(indices)
    rows=[]
    with torch.no_grad():
        for pos,i in enumerate(indices):
            item=data.get(i)
            assert item["split"]=="validation"
            current=item["current"]; seed=168000+i
            features,meta=runtime.action_conditioning_pass(current,seed)
            assert not meta["GT_future_in_condition"] and meta["camera_order"]==["external","wrist"]
            memories=runtime.memories(features,current)
            cost,per=objective.spatial_loss(memories,targets(current))
            if action_reference is None:
                with patch.object(runtime,"action_conditioning_pass",return_value=(features,meta)), \
                     patch.object(runtime,"memories",return_value=memories):
                    a,b=losses(runtime,runtime.predict_action(current,seed),item)
            else:
                recorded=action_reference[pos]
                assert recorded["key"]==item["key"]
                a,b=recorded["mae"],recorded["first_four"]
            rows.append(dict(index=i,key=item["key"],episode=item["episode_index"],mae=a,first_four=b,
                             spatial=float(cost),per_reader_view=per.cpu().tolist()))
    return rows


def step(runtime,opt,data,r,targets,weight,enabled,inspect=False):
    import torch

    index=r["index"]; item=data.at(r["window"])
    assert item["split"]=="train" and item["key"]==r["key"]
    runtime.train_mode()
    opt.zero_grad(set_to_none=True)
    action,memories=actor_memory(runtime,item,index)
    auxiliary=None
    gradient=None
    if enabled:
        auxiliary,_=objective.spatial_loss(memories,targets(item["current"]))
        if inspect:
            params=[p for p in runtime.e.transformer.parameters() if p.requires_grad]
            grads=torch.autograd.grad(weight*auxiliary,[*memories,*params],retain_graph=True,allow_unused=True)
            support=objective.gradient_support(grads[:8])
            magnitude=norms(grads[8:])
            assert np.isfinite(magnitude) and magnitude>0
            gradient=dict(video_lora=magnitude,current_cells=support,future_direct_zero=True)
        (action+weight*auxiliary).backward()
    else:
        action.backward()
    video=None
    if item["future_valid"].all():
        v=runtime.video_training_pass(item["current"],item["future_rgb"],110000+index)
        v.backward(); video=float(v.detach())
    clip=torch.nn.utils.clip_grad_norm_([p for p in runtime.model.parameters() if p.requires_grad],1.)
    assert torch.isfinite(clip) and torch.isfinite(action)
    opt.step()
    return dict(step=index+1,key=item["key"],action=float(action.detach()),video=video,
                spatial=None if auxiliary is None else float(auxiliary.detach()),gradient=gradient)


def run(mode,smoke_job=None):
    import torch
    from v6.data import Windows
    from v34.verify_training import same_values
    from v67_arps.utils import fingerprint
    from v92_checkpoint_io.checkpoint import load, save
    from v98_native_relation_qualification.qualify import state
    from v124_future_noise_medoid import screen
    from v168_clean_object_motion_alignment.qualify import optimizer

    device=allocation()
    assert_training_allowed()
    assert "H100" in torch.cuda.get_device_name().upper()
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    p=checked()
    out=BASE/f"GPU_{os.environ['SLURM_JOB_ID']}_{mode}"; out.mkdir()
    targets=teacher_model()
    rt=screen.restore(out/"runtime",screen.checked())
    opt=optimizer(rt)
    initial=p["checkpoint"]
    assert load(initial["receipt"],rt,read(p["anchor_plan"]),opt)["step"]==baseline.START
    assert fingerprint(rt.model)==initial["fingerprint"] and rt.teacher is None
    control_history=json_lines(baseline.NATIVE/"updates.jsonl")
    data=Windows("train")
    if mode=="smoke":
        assert smoke_job is None
        weight,ratios=calibrate(rt,targets,p)
        assert load(initial["receipt"],rt,read(p["anchor_plan"]),opt)["step"]==baseline.START
        assert fingerprint(rt.model)==initial["fingerprint"]
        write(out/"weight.json",dict(weight=weight,ratios=ratios))
        prior=[]
        prefix=0
        end=SMOKE
        write(out/"initial_subset.json",validate(rt,targets,p,subset=True))
        assert load(initial["receipt"],rt,read(p["anchor_plan"]),opt)["step"]==baseline.START
    else:
        slurm_done(smoke_job)
        smoke=BASE/f"GPU_{smoke_job}_smoke"
        proof=read(smoke/"completed.json")
        assert proof["plan"]==p["identity_sha256"] and proof["actual_updates"]==SMOKE and proof["restore_exact"]
        assert sha(smoke/"updates.jsonl")==proof["trace_sha256"] and sha(smoke/"weight.json")==proof["weight_sha256"]
        weight=read(smoke/"weight.json")["weight"]
        prior=json_lines(smoke/"updates.jsonl");prefix=len(prior);end=len(p["schedule"])
        assert prefix==SMOKE and prior[3]["gradient"]["video_lora"]>0
        native=read(baseline.NATIVE/"initial.json")["action_windows"]
        initial_rows=validate(rt,targets,p)
        assert [{k:r[k] for k in ("key","mae","first_four")} for r in initial_rows]==native
        write(out/"initial.json",initial_rows)
        assert load(proof["point"]["receipt"],rt,p,opt)["step"]==baseline.START+prefix
        assert fingerprint(rt.model)==proof["point"]["fingerprint"]
        for r in p["schedule"][:prefix]:
            data.at(r["window"])
        write(out/"weight.json",read(smoke/"weight.json"))
    print("SPATIAL_TRAIN_START",mode,prefix,weight,flush=True)
    trace=out/"updates.jsonl"
    with trace.open("x",buffering=1) as stream:
        for r in prior:
            stream.write(json.dumps(r)+"\n")
        for i in range(prefix,end):
            r=step(rt,opt,data,p["schedule"][i],targets,weight,i>=3,inspect=(i==3))
            if i<4:
                assert all(r[k]==control_history[i][k] for k in ("step","key","action","video")), (r,control_history[i])
            assert r["spatial"] is None or np.isfinite(r["spatial"])
            stream.write(json.dumps(r)+"\n")
            if i<4 or (i+1)%50==0:
                print("SPATIAL_UPDATE",r,flush=True)
            if r["step"] in MILESTONES:
                write(out/f"validation_{r['step']}.json",validate(rt,targets,p))
                if r["step"]!=baseline.END:
                    path=out/f"checkpoint_{r['step']}.pt.gz"
                    receipt=save(path,rt,opt,r["step"],data.coverage_report(),p)
                    write(out/f"checkpoint_{r['step']}_receipt.json",receipt)
    if mode=="smoke":
        write(out/"final_subset.json",validate(rt,targets,p,subset=True))
    coverage=data.coverage_report()
    assert coverage["split"]=="train" and (mode=="smoke" or coverage["unique_episodes"]==308)
    point=baseline.START+end
    receipt=save(out/f"checkpoint_{point}.pt.gz",rt,opt,point,coverage,p)
    command=Windows("validation").get(0)["current"]
    prior_action=rt.predict_action(command,19)
    before=state(rt,opt)
    with torch.no_grad():
        next(x for x in rt.model.parameters() if x.requires_grad).add_(.01)
        next(iter(opt.state.values()))["exp_avg"].add_(.02)
    assert load(receipt,rt,p,opt)["step"]==point and same_values(before,state(rt,opt))
    assert np.array_equal(rt.predict_action(command,19),prior_action) and rt.teacher is None
    saved=dict(step=point,receipt=receipt,fingerprint=fingerprint(rt.model),full_restore_exact=True)
    if mode!="smoke":
        # Independently score the archived equal-budget control on these same teacher and video seeds.
        archived=read(baseline.control.PLAN)
        assert load(p["control"]["receipt"],rt,archived)["step"]==baseline.END
        assert fingerprint(rt.model)==p["control"]["fingerprint"]
        control=read(p["control"]["validation"])["action_windows"]
        write(out/"matched_validation_15000.json",validate(rt,targets,p,action_reference=control))
    write(out/"completed.json",dict(utc=now(),job=os.environ["SLURM_JOB_ID"],node=device["NodeList"],
          mode=mode,plan=p["identity_sha256"],actual_updates=end,updates_in_this_job=end-prefix,
          no_teacher_in_policy=True,only_original_clean=True,shared_writes=0,
          coverage=coverage,trace_sha256=sha(trace),weight_sha256=sha(out/"weight.json"),
          point=saved,restore_exact=True))


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("prepare","smoke","full"))
    cli.add_argument("smoke_job",nargs="?")
    arg=cli.parse_args()
    prepare() if arg.stage=="prepare" else run(arg.stage,arg.smoke_job)
