"""Distil a calibrated stereo posterior into the existing action reader."""

from argparse import ArgumentParser
from collections import defaultdict
import json
import os
from pathlib import Path
import subprocess
from unittest.mock import patch

import numpy as np
from scipy.special import softmax

from v33.common import allocation, digest, now, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v186_action_attention_grounding import probe as spatial
from v187_inference_query_grounding import qualify as queries
from v188_inference_grounded_policy import production as updates
from v218_proprio_memory_projection.screen import losses
from v227_clean_metric_geometry.depth import read
from v229_wrist_depth_policy import prepare as native_history
from v294_stereo_action_reader import qualify as source
from v302_stereo_clean_calibration import calibrate

BASE=Path(__file__).resolve().parent
PLAN=BASE/"plan.json"
ARMS=("matched_native","stereo_distillation")
START=10000
STEPS=512


def prepare():
    assert not PLAN.exists()
    updates.native.assert_training_allowed()
    slurm_done((calibrate.BASE/"submission.txt").read_text().strip())
    receipt=calibrate.BASE/"verified.json"
    p=read(receipt)
    assert p["gate_passed"] and p["only_original_clean"] and (p["fitting_episodes"],p["fitting_windows"])==(148,321)
    q=read(source.PLAN)
    reader=source.JointReader(q)
    rigs={r["task_index"]:r for r in q["tasks"]}
    args=(rigs,reader.heights,reader.resolution,reader.shift)
    rows=read(calibrate.stereo.measure.PLAN)["rows"]
    archives={}
    for part in ("train","validation"):
        path=calibrate.stereo.ARCHIVE/f"{part}.npz"
        assert sha(path)==read(calibrate.PLAN)["sources"][str(path)]
        with np.load(path,allow_pickle=False) as data:
            archives[part]=(data["states"],data["dinov2"])
    train=rows["train"]
    ids=np.asarray([r["window"]["episode_index"] for r in train])
    fold=np.searchsorted(np.unique(ids),ids)%5
    labels=[]
    for k in range(5):
        included,excluded=(np.flatnonzero(fold!=k),np.flatnonzero(fold==k))
        assert not set(ids[included])&set(ids[excluded])
        model=calibrate.fit_submodels(included,train,*archives["train"])
        labels.extend(calibrate.values(model,train,*archives["train"],excluded,*args))
    held=calibrate.values(reader.fits,rows["validation"],*archives["validation"],range(len(rows["validation"])),*args)
    power=p["scales"]["single_prior"]["power"]

    def pack(values):
        return [dict(window=r["window"],probabilities=softmax(power*r["entries"]["single_prior"][0]).tolist())
                for r in values]

    training=pack(labels)
    held=pack(held)
    assert len(training)==321 and len(held)==47 and not {r["window"]["episode_index"] for r in training}&{
        r["window"]["episode_index"] for r in held}
    training.sort(key=lambda r:digest([303,r["window"]]))
    per_task={}
    for r in training:
        per_task.setdefault(r["window"]["task_index"],r)
    assert per_task
    history=read(native_history.PLAN)
    assert history["original_clean_only"] and history["checkpoint"]==q["checkpoint"]
    ordered=[]
    for i,r in enumerate(history["schedule"][:STEPS]):
        assert r["index"]==START+i and r["window"]["split"]=="train"
        ordered.append(dict(index=r["index"],window=r["window"],reference={"key":r["key"]},
                            label=(i//4 if i%4==3 else None)))
    assert len(ordered)==STEPS and len({s["window"]["episode_index"] for s in ordered})==308
    files=(Path(__file__),BASE/"GPU.sbatch",BASE/"AUDIT_CPU.sbatch",receipt,calibrate.PLAN,source.PLAN,
           native_history.PLAN,native_history.NATIVE/"updates.jsonl",native_history.NATIVE/"initial.json",
           Path(queries.__file__),Path(spatial.__file__),Path(updates.__file__))
    plan=dict(utc=now(),original_clean_only=True,initial=history["checkpoint"],anchor=history["anchor_plan"],
              matched_history=str(native_history.NATIVE/"updates.jsonl"),validation_indices=history["validation_indices"],
              labels=training,held=held,schedule=ordered,calibration=list(per_task.values()),new_updates_each=STEPS,
              treatment="KL from stereo distribution to conditioned original first-step current-wrist attention",
              teacher_available_only_in_loss=True,teacher_power=power,unchanged_native_action_architecture=True,
              coefficient_rule="minimum of 0.10/median and 0.25/p95 of the clean auxiliary-to-native memory gradient ratio",
              sources={str(f):sha(f) for f in files})
    plan["identity_sha256"]=digest(plan)
    write(PLAN,plan)


def checked():
    p=read(PLAN)
    assert p["identity_sha256"]==digest({k:v for k,v in p.items() if k!="identity_sha256"})
    assert all(sha(f)==h for f,h in p["sources"].items()) and p["original_clean_only"]
    return p


def target(runtime,obs,label,seed):
    import torch

    features,meta=runtime.action_conditioning_pass(obs,seed)
    assert not meta["GT_future_in_condition"] and meta["camera_order"]==["external","wrist"]
    memory=runtime.memories(features,obs)
    q,k=queries.first_from_noise(runtime,obs,memory,seed)
    log_weight=spatial.wrist_log_distribution(q,k,spatial.first_reader(runtime).heads)
    y=torch.tensor(label["probabilities"],device=log_weight.device,dtype=torch.float32)
    assert y.shape==(196,) and torch.isfinite(y).all() and (y>0).all()
    y=y/y.sum()
    return (y*(y.log()-log_weight)).sum(),memory[0]


def calibrate_weight(runtime,examples):
    import torch

    data=updates.native.Windows("train")
    ratios=[]
    runtime.train_mode()
    for i,r in enumerate(examples):
        item=data.at(r["window"])
        assert item["split"]=="train"
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            regular,memory=updates.native.actor(runtime,item,303000+i)
            before,=torch.autograd.grad(regular,memory)
            loss,memory=target(runtime,item["current"],r,304000+i)
            after,=torch.autograd.grad(loss,memory)
        queries.direct_wrist(after)
        ratio=float(after.float().norm()/before.float().norm())
        assert np.isfinite(ratio) and ratio>0
        ratios.append(ratio)
    return min(.10/np.median(ratios),.25/np.quantile(ratios,.95)),ratios


def validation(runtime,p):
    import torch

    runtime.model.eval()
    data=updates.native.Windows("validation")
    action,alignment=[],[]
    with torch.no_grad():
        for i in p["validation_indices"]:
            item=data.get(i)
            pred=runtime.predict_action(item["current"],168000+i)
            a,b=losses(runtime,pred,item)
            action.append(dict(key=item["key"],episode=item["episode_index"],mae=a,first_four=b))
        for label in p["held"]:
            w=label["window"]
            item=data.at(w)
            kl,_=target(runtime,item["current"],label,303500+10000*w["episode_index"]+w["frame"])
            alignment.append(dict(window=w,kl=float(kl.detach())))
    return dict(action=action,alignment=alignment)


def run(arm):
    import torch
    from v34.verify_training import same_values
    from v67_arps.utils import fingerprint
    from v92_checkpoint_io.checkpoint import load,save
    from v98_native_relation_qualification.qualify import state

    assert "H100" in torch.cuda.get_device_name().upper()
    device=allocation()
    updates.native.assert_training_allowed()
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    p=checked()
    job=os.environ["SLURM_JOB_ID"]
    out=BASE/f"GPU_{job}_{arm}"
    out.mkdir()
    rt=updates.native.restore(out/"runtime",updates.native.native_plan())
    optimizer=updates.native.optimizer(rt)
    begin=p["initial"]
    assert load(begin["receipt"],rt,read(p["anchor"]),optimizer)["step"]==START
    assert fingerprint(rt.model)==begin["fingerprint"] and rt.teacher is None
    initial=validation(rt,p)
    weight,ratios=calibrate_weight(rt,p["calibration"])
    assert load(begin["receipt"],rt,read(p["anchor"]),optimizer)["step"]==START
    assert fingerprint(rt.model)==begin["fingerprint"]
    write(out/"initial.json",dict(weight=weight,ratios=ratios,validation=initial,fingerprint=begin["fingerprint"]))
    data=updates.native.Windows("train")
    path=out/"updates.jsonl"
    unseen=True
    with patch.object(updates.qualify,"objective",target),path.open("x",buffering=1) as stream:
        for row in p["schedule"]:
            index=row["label"]
            sample=dict(row,label=p["labels"][index] if index is not None and arm==ARMS[1] else None)
            measured=updates.update(rt,optimizer,data,sample,weight,unseen)
            unseen=unseen and not measured["gradient"]
            stream.write(json.dumps(measured)+"\n")
            if measured["step"]%64==0 or measured["gradient"]:
                print("STEREO_DISTILL_UPDATE",arm,measured,flush=True)
    final=validation(rt,p)
    coverage=data.coverage_report()
    assert coverage["split"]=="train" and coverage["unique_episodes"]==308
    receipt=save(out/"checkpoint_10512.pt.gz",rt,optimizer,START+STEPS,coverage,p)
    fixture=updates.native.Windows("validation").get(0)["current"]
    cmd=rt.predict_action(fixture,29)
    prior=state(rt,optimizer)
    assert load(receipt,rt,p,optimizer)["step"]==START+STEPS and same_values(state(rt,optimizer),prior)
    assert np.array_equal(cmd,rt.predict_action(fixture,29))
    write(out/"completed.json",dict(utc=now(),plan=p["identity_sha256"],job=job,node=device["NodeList"],arm=arm,
          actual_updates=STEPS,coverage=coverage,initial_sha256=sha(out/"initial.json"),trace_sha256=sha(path),
          fingerprint=fingerprint(rt.model),final=final,receipt=receipt,restore_exact=True,
          no_teacher_in_policy=True,original_clean_only=True,shared_writes=0,new_rollouts=0))


def audit(parent):
    p=checked()
    raw=subprocess.check_output(["sacct","-X","-n","-P","-j",parent,"-o","JobID,JobIDRaw,State,ExitCode"],text=True)
    jobs={int(j.rsplit("_",1)[1]):i for j,i,status,code in (l.split("|") for l in raw.splitlines())
          if j.startswith(parent+"_") and (status,code)==("COMPLETED","0:0")}
    assert set(jobs)=={0,1}
    outputs,origins,traces={}, {}, {}
    reference=[json.loads(line) for line in Path(p["matched_history"]).read_text().splitlines()][:STEPS]
    for i,arm in enumerate(ARMS):
        out=BASE/f"GPU_{jobs[i]}_{arm}"
        result=read(out/"completed.json")
        outputs[arm]=result
        assert result["plan"]==p["identity_sha256"] and result["actual_updates"]==STEPS and result["restore_exact"]
        assert result["no_teacher_in_policy"] and result["original_clean_only"] and result["shared_writes"]==result["new_rollouts"]==0
        assert result["trace_sha256"]==sha(out/"updates.jsonl")
        assert result["receipt"]["sha256"]==sha(result["receipt"]["path"])
        traces[arm]=[json.loads(l) for l in (out/"updates.jsonl").read_text().splitlines()]
        assert len(traces[arm])==STEPS
        assert result["initial_sha256"]==sha(out/"initial.json")
        origins[arm]=read(out/"initial.json")
    assert origins[ARMS[0]]==origins[ARMS[1]]
    for i,(a,b,r) in enumerate(zip(*traces.values(),reference,strict=True)):
        assert a["step"]==b["step"]==r["step"] and a["key"]==b["key"]==r["key"]
        assert a["action"]==r["action"] and a["video"]==r["video"] and a["auxiliary"] is None
        if i<=3:
            assert a["action"]==b["action"] and a["video"]==b["video"]
        assert (b["auxiliary"] is not None)==(p["schedule"][i]["label"] is not None)
    assert traces[ARMS[1]][3]["gradient"]["video_lora_gradient"]>0
    assert outputs[ARMS[0]]["fingerprint"]!=outputs[ARMS[1]]["fingerprint"]
    metrics={}
    for scope,fields in (("action",("mae","first_four")),("alignment",("kl",))):
        a,b=(outputs[k]["final"][scope] for k in ARMS)
        groups=defaultdict(list)
        for x,y in zip(a,b,strict=True):
            key="key" if scope=="action" else "window"
            assert x[key]==y[key]
            episode=x["episode"] if scope=="action" else x["window"]["episode_index"]
            groups[episode].append([[q[k] for k in fields] for q in (x,y)])
        pairs=np.asarray([np.mean(v,axis=0) for v in groups.values()])
        draws=np.random.default_rng(303).integers(len(groups),size=(10000,len(groups)))
        intervals=np.quantile((pairs[:,1]-pairs[:,0])[draws].mean(1),[.025,.975],axis=0).T
        metrics[scope]={k:dict(matched=float(pairs[:,0,j].mean()),candidate=float(pairs[:,1,j].mean()),
                               delta95=intervals[j].tolist(),episodes=len(groups)) for j,k in enumerate(fields)}
    a=metrics["action"]
    eligibility=metrics["alignment"]["kl"]["delta95"][1]<0 and all(r["candidate"]<=1.03*r["matched"] for r in a.values())
    write(BASE/"verified.json",dict(utc=now(),jobs=jobs,plan=p["identity_sha256"],actual_updates_each=STEPS,
          metrics=metrics,independent_clean_fit_and_validation=True,qualification_passed=eligibility,
          new_rollouts=0,receipts={arm:outputs[arm]["receipt"] for arm in ARMS}))
    print(metrics,eligibility,flush=True)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("prepare","run","audit"))
    parser.add_argument("argument",nargs="?")
    args=parser.parse_args()
    if args.stage=="prepare":
        prepare()
    elif args.stage=="run":
        run(ARMS[int(args.argument)])
    else:
        audit(args.argument)
