"""Matched native policies with and without verified bilateral contact supervision."""

import fcntl
import json
import os
from collections import defaultdict
from pathlib import Path
from statistics import mean, median
from unittest.mock import patch
import sys

import numpy as np

from v33.common import ROOT, allocation, digest, now, sha, write
from v107_action_key_main.common import assert_training_allowed
from v110_key_selected_evaluation.dispatch_ood import submit
from v166_clean_object_motion_readout.probe import read, slurm_done
from v213_bilateral_contact_readout import conditioning_audit, probe, spatial, validate
from v214_bilateral_contact_alignment import qualify


BASE = Path(__file__).resolve().parent
PLAN = BASE / "plan.json"
HISTORY = ROOT / "alignment/v154_wrist_metric_correspondence/native_schedule.json"
START = 10_000
SHORT = 768
FULL = 5_000
ARMS = ("matched_native", "bilateral_contact")


def window(row, split):
    return dict(episode_index=row["episode"], frame=row["frame"], task_index=row["task"], split=split)


def make_schedule(history, contact, dataset):
    by_episode = defaultdict(list)
    for label_index, row in enumerate(contact["train"]):
        original = dataset[row["episode"]]
        assert original["split"] == "train" and original["task_index"] == row["task"]
        by_episode[row["episode"]].append(dict(window=window(row, "train"), index=label_index))
    episodes = sorted(by_episode, key=lambda x:digest(["contact",x]))
    for rows in by_episode.values():
        rows.sort(key=lambda x:digest(["contact_window",x["window"]]))
    assert len(episodes) == 154
    result = []
    for i, old in enumerate(history["rows"]):
        w = old["window"]
        original = dataset[w["episode_index"]]
        assert w["split"] == original["split"] == "train" and w["task_index"] == original["task_index"]
        assert old["index"] == history["start"] + i
        assert old["reference"]["key"] == f'episode{w["episode_index"]}:frame{w["frame"]}'
        label = None
        if i % 4 == 3:
            cycle, pos = divmod(i//4, len(episodes))
            source = by_episode[episodes[pos]]
            label = source[cycle % len(source)]
        result.append(dict(index=START+i, window=w, reference=dict(key=old["reference"]["key"]), label=label))
    assert len(result) == FULL and sum(r["label"] is not None for r in result) == FULL//4
    assert len({r["window"]["episode_index"] for r in result[:SHORT]}) == 308
    assert {r["label"]["window"]["episode_index"] for r in result[:SHORT] if r["label"]} == set(episodes)
    return result


def checked():
    p = read(PLAN)
    assert p["identity_sha256"] == digest({k:v for k,v in p.items() if k != "identity_sha256"})
    assert p["original_clean_only"] and all(sha(f) == h for f,h in p["sources"].items())
    return p


def admit():
    assert_training_allowed()
    job = (qualify.BASE / "gpu_job.txt").read_text().strip()
    slurm_done(job)
    qualifier = qualify.BASE / f"GPU_{job}" / "completed.json"
    q = read(qualifier)
    original = probe.checked()
    assert q["job"] == job and q["plan"] == read(qualify.PLAN)["identity_sha256"]
    assert q["original_clean_only"] and q["actual_action_reader_verified"] and q["direct_wrist_only"]
    assert q["model_unchanged"] and q["policy_updates"] == q["new_rollouts"] == 0
    assert len({x["task"] for x in q["verified"]}) == 9
    ratios = [x["native_action_gradient"]/x["contact_wrist_gradient"] for x in q["verified"]]
    assert all(x["video_lora_gradient"]>0 and x["cache_abs_max"]==0 for x in q["verified"])
    split = ROOT / "dataset_split_v3.json"
    ds = {r["episode_index"]:r for r in read(split)["episodes"]}
    history = read(HISTORY)
    assert history["training_clean_only"] and original["checkpoint"]["step"] == START
    original_policy_source = Path(original["checkpoint_plan"])
    readout = probe.BASE / "conditioned_spatial_verified.json"
    admitted_features = probe.BASE / "GPU_7210394" / "completed.json"
    assert sha(admitted_features) == read(readout)["feature_receipt_sha256"]
    from v124_future_noise_medoid.screen import checked as native_plan

    sources = (Path(__file__), BASE/"audit.py", BASE/"TRAIN_GPU.sbatch", BASE/"VERIFY_CPU.sbatch",
               HISTORY, split, qualifier, qualify.PLAN, readout, admitted_features, probe.PLAN, original_policy_source)
    p = dict(utc=now(), original_clean_only=True, precursor_sha256=original["checkpoint"]["receipt"]["sha256"],
             qualification_job=job, contact_feature_receipt=str(admitted_features), contact_readout=str(readout),
             validation_indices=native_plan()["validation_indices"], schedule=make_schedule(history,original["records"],ds),
             control_arms=list(ARMS), relative_gradient_target=.15, weight=.15*median(ratios), steps_per_arm=SHORT,
             qualification_only=True, team_disk_bytes_reserved=0, sources={str(f):sha(f) for f in sources})
    p["identity_sha256"] = digest(p)
    with (BASE/"submit.lock").open("a") as hold:
        fcntl.flock(hold,fcntl.LOCK_EX)
        assert not (BASE/"submission.json").exists() and not PLAN.exists()
        write(PLAN,p)
        parent = os.environ["SLURM_JOB_ID"]
        gpu = submit([f"--dependency=afterok:{parent}","--kill-on-invalid-dep=yes",str(BASE/"TRAIN_GPU.sbatch")])
        assert gpu
        audit = submit([f"--dependency=afterok:{gpu}","--kill-on-invalid-dep=yes",str(BASE/"VERIFY_CPU.sbatch"),gpu])
        assert audit
        write(BASE/"submission.json",dict(utc=now(),train_array=gpu,audit=audit,admission=parent,plan=p["identity_sha256"]))
    print("CONTACT_PAIRED_SUBMISSION",gpu,audit,p["weight"],flush=True)


def fit_head(plan, prior):
    receipt = read(plan["contact_feature_receipt"])
    source = prior["records"]
    train, held = (validate.load(receipt["assets"][k],source[k]) for k in ("train","validation"))
    x = train["geometry"]
    location = x.mean(0)
    spread = np.maximum(x.std(0),1e-4)
    geometry, mask = spatial.fields(train,source["train"],location,spread)
    dense = train["dense"].astype(np.float64)
    centre = dense[mask].mean(0)
    scale = np.maximum(dense[mask].std(0),1e-4)
    design = np.concatenate([geometry,np.clip((dense-centre)/scale,-5,5)],axis=-1)
    weights = spatial.weight_by_episode(train["episode"],np.ones(len(x)))
    target = spatial.targets(train["labels"],mask)
    fit = []

    def solve(*args, **kwargs):
        result = conditioning_audit.solve(*args,**kwargs)
        fit.append(float(result.fun))
        return result

    with patch.object(spatial,"minimize",solve):
        coefficients = spatial.fit(design,mask,target,weights)
    assert abs(fit[0] - read(plan["contact_readout"])["fits"][1]["objective"]) < 1e-10
    geom, visual = coefficients[:-probe.DIM],coefficients[-probe.DIM:]
    g_val, m_val = spatial.fields(held,source["validation"],location,spread)
    return (centre,scale,visual),(geometry@geom,mask,target),(g_val@geom,m_val,spatial.targets(held["labels"],m_val))


def contact_seed(label):
    w = label["window"]
    return 213000 + 2000*w["episode_index"] + w["frame"]


def scores(native, runtime, plan, rows, projection, head, evaluation):
    import torch

    ds = native.Windows("validation")
    runtime.model.eval()
    actions, fields = [], []
    base, masks, targets = evaluation
    with torch.no_grad():
        for index in plan["validation_indices"]:
            item = ds.get(index)
            command = runtime.predict_action(item["current"],168000+index)
            predicted = native.normalized_actions(command,runtime.adapter.stats)
            error = np.abs(predicted[:,:6]-item["actions"][:,:6])
            use = item["action_mask"][:,:6].astype(bool)
            actions.append(dict(key=item["key"],mae=float(error[use].mean()),first_four=float(error[:4][use[:4]].mean())))
        xy = torch.as_tensor(spatial.XY,device="cuda",dtype=torch.float32)
        for i,row in enumerate(rows):
            w = window(row,"validation")
            item = ds.at(w)
            memory = native.current(runtime,item,contact_seed(dict(window=w)))
            feature = probe.grids(memory,projection)[1].half().float()
            centre,scale,coefs = head
            logits = base[i] + ((feature-centre)/scale).clamp(-5,5) @ coefs
            mask = masks[i]
            logprob = logits[mask].log_softmax(dim=0)
            guessed = (logprob.exp().T @ xy[mask]).cpu().numpy()
            error = 256*np.linalg.norm(guessed - np.array([row["left"],row["right"]]),axis=-1)
            cost = float(-(targets[i][mask]*logprob).sum()/2)
            fields.append(dict(episode=row["episode"],frame=row["frame"],task=row["task"],nll=cost,error_px=error.tolist()))
    return dict(action_windows=actions,contact_windows=fields,action_mae=mean(r["mae"] for r in actions),
                first_four=mean(r["first_four"] for r in actions))


def train():
    import torch
    from v92_checkpoint_io.checkpoint import load
    from v168_clean_object_motion_alignment import qualify as native
    from v179_dense_wrist_alignment.qualify import direct_wrist

    assert_training_allowed()
    node = allocation()
    assert "H100" in torch.cuda.get_device_name().upper()
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    plan = checked()
    prior = probe.checked()
    arm = ARMS[int(os.environ["SLURM_ARRAY_TASK_ID"])]
    jid = os.environ["SLURM_JOB_ID"]
    out = BASE/f"GPU_{jid}_{arm}"
    out.mkdir()
    params, train_targets, val_targets = fit_head(plan,prior)

    def cuda(v):
        return torch.as_tensor(v,device="cuda",dtype=torch.bool if v.dtype==np.bool_ else torch.float32)

    head = tuple(map(cuda,params))
    training = tuple(map(cuda,train_targets))
    validation = tuple(map(cuda,val_targets))
    projection = torch.randn((2048,probe.DIM),generator=torch.Generator().manual_seed(probe.SEED)).cuda()/probe.DIM**.5
    runtime = native.restore(out/"runtime",native.native_plan())
    point = prior["checkpoint"]
    opt = native.optimizer(runtime)
    assert load(point["receipt"],runtime,read(prior["checkpoint_plan"]),opt)["step"] == START
    before = native.fingerprint(runtime.model)
    assert point["fingerprint"] == before and runtime.teacher is None
    rows = prior["records"]["validation"]
    initial = scores(native,runtime,plan,rows,projection,head,validation)
    write(out/"initial.json",initial)
    data = native.Windows("train")
    weight = plan["weight"] if arm=="bilateral_contact" else 0.

    def auxiliary(memory,item,row,unused,projection,head):
        i = row["index"]
        values = [t[i] for t in training]
        return qualify.differentiable_loss(memory,projection,*values,*head)

    gradient = None
    stream_path = out/"updates.jsonl"
    with patch.multiple(native,auxiliary=auxiliary,seed=contact_seed,assert_current=direct_wrist), stream_path.open("x",buffering=1) as stream:
        for spec in plan["schedule"][:plan["steps_per_arm"]]:
            record = native.update(runtime,opt,data,spec,weight,None,projection,head,gradient is None)
            gradient = gradient or record["gradient"]
            stream.write(json.dumps(record)+"\n")
            if (record["step"]-START)%64==0:
                print("CONTACT_ACTUAL_STEP",arm,record["step"],flush=True)
    final = scores(native,runtime,plan,rows,projection,head,validation)
    write(out/"final.json",final)
    with patch.multiple(native.recovery,START=START,UPDATES=plan["steps_per_arm"]):
        recovery = native.recovery.roundtrip(runtime,opt,data,plan)
    cover = data.coverage_report()
    assert all(recovery.values()) and cover["unique_episodes"]==308 and cover["split"]=="train"
    assert bool(gradient) == bool(weight)
    write(out/"completed.json",dict(utc=now(),job=jid,arm=arm,node=node["NodeList"],plan=plan["identity_sha256"],
          initial_model=before,final_model=native.fingerprint(runtime.model),step=START+plan["steps_per_arm"],
          update_sha256=sha(stream_path),initial_sha256=sha(out/"initial.json"),final_sha256=sha(out/"final.json"),
          coverage=cover,video_gradient=gradient,weight=weight,recovery=recovery,original_clean_only=True,
          team_disk_writes=0,new_rollouts=0,teacher_in_policy=False))


if __name__ == "__main__":
    admit() if sys.argv[1:]==["--admit"] else train()
