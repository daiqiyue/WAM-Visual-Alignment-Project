"""Add wrist depth supervision to the native action/video continuation."""

import json
import os
from statistics import mean

import numpy as np
import torch

from v6.data import Windows
from v33.common import allocation, now, sha, write
from v34.verify_training import same_values
from v67_arps.utils import fingerprint
from v92_checkpoint_io.checkpoint import load, save
from v98_native_relation_qualification.qualify import state
from v107_action_key_main.common import assert_training_allowed
from v124_future_noise_medoid import screen
from v159_carried_region_alignment.qualify import actor
from v168_clean_object_motion_alignment.qualify import current, optimizer
from v204_local_foreground_alignment.data import DIM, SEED
from v216_contact_direct.live_readback import json_lines
from v218_proprio_memory_projection.screen import losses
from v221_surface_consistency.train import calibrated_weight
from v227_clean_metric_geometry.depth import read
from v228_action_metric_depth.qualify import auxiliary, features, gradient_metrics, permitted_support

from .prepare import END, NATIVE, OUT, START, checked


def depth_seed(w):
    return 176000+10000*w["episode_index"]+w["frame"]


def inputs(label, device):
    rows = label["pairs"]
    tiles = torch.tensor([r["pair"] for r in rows],device=device,dtype=torch.long)
    baseline, target = (torch.tensor([r[k] for r in rows],device=device,dtype=torch.float32)
                        for k in ("geometry","target"))
    return tiles, baseline, target


def calibrate(runtime, dataset, plan, projection, weights, params):
    proof = []
    runtime.train_mode()
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        for idx in plan["calibration"]:
            label = plan["training_labels"][idx]
            window = label["window"]
            item = dataset.at(window)
            seed = depth_seed(window)
            primary, memory = actor(runtime,item,seed-100000)
            tiles, offset, z = inputs(label,memory.device)
            loss = auxiliary(memory,projection,1,tiles,offset,weights,z)
            first = torch.autograd.grad(primary,params,retain_graph=True,allow_unused=True)
            direct, *other = torch.autograd.grad(loss,[memory,*params],allow_unused=True)
            values = gradient_metrics(first,other)
            proof.append(dict(window=window,tiles=permitted_support(direct,1,tiles),
                              ratio=values["depth_norm"]/values["native_norm"],**values))
            del first, other
    return calibrated_weight([r["ratio"] for r in proof]), proof


def step(runtime, opt, train, spec, label, coef, projection, weights, params, inspect):
    index = spec["index"]
    item = train.at(spec["window"])
    assert item["split"] == "train" and item["key"] == spec["key"]
    runtime.train_mode()
    opt.zero_grad(set_to_none=True)
    ordinary, _ = actor(runtime,item,index)
    ordinary.backward()
    video = None
    if item["future_valid"].all():
        clip_loss = runtime.video_training_pass(item["current"],item["future_rgb"],110000+index)
        clip_loss.backward()
        video = float(clip_loss.detach())
    depth_loss, weighted_norm, direct_tiles = None,None,None
    if label is not None:
        w = label["window"]
        example = train.at(w)
        seed = depth_seed(w)
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            memory = current(runtime,example,seed)
            tiles, offset, z = inputs(label,memory.device)
            value = auxiliary(memory,projection,1,tiles,offset,weights,z)
            requested = [memory,*params] if inspect else params
            gradients = torch.autograd.grad(coef*value,requested,allow_unused=True)
        if inspect:
            direct_tiles = permitted_support(gradients[0],1,tiles)
            gradients = gradients[1:]
        depth_loss = float(value.detach())
        weighted_norm = sum(float(g.float().square().sum()) for g in gradients if g is not None)**.5
        assert np.isfinite([depth_loss,weighted_norm]).all() and weighted_norm>0
        with torch.no_grad():
            for param, grad in zip(params,gradients,strict=True):
                if grad is not None:
                    if param.grad is None:
                        param.grad = grad.detach()
                    else:
                        param.grad.add_(grad)
    clip = torch.nn.utils.clip_grad_norm_([p for p in runtime.model.parameters() if p.requires_grad],1.)
    assert torch.isfinite(ordinary) and torch.isfinite(clip)
    opt.step()
    return dict(step=index+1,key=item["key"],action=float(ordinary.detach()),video=video,
                depth=depth_loss,weighted_depth_gradient=weighted_norm,direct_wrist_tiles=direct_tiles,clip=float(clip))


@torch.no_grad()
def validate(runtime, plan, out, number, projection, weights):
    data = Windows("validation")
    runtime.model.eval()
    actions, depth_rows = [], []
    by_episode = {}
    for index in plan["validation_indices"]:
        item = data.get(index)
        control = runtime.predict_action(item["current"],168000+index)
        mae, first = losses(runtime,control,item)
        actions.append(dict(key=item["key"],mae=mae,first_four=first))
    for label in plan["held_labels"]:
        window = label["window"]
        item = data.at(window)
        memory = current(runtime,item,depth_seed(window))
        tiles, baseline, target = inputs(label,memory.device)
        grid = features(memory,projection)[1]
        visual = baseline + (grid[tiles[:,0]]-grid[tiles[:,1]])@weights
        obs = dict(window=window,prediction=visual.cpu().tolist(),target=target.cpu().tolist(),
                   geometry=baseline.cpu().tolist(),sign_valid=[r["sign_valid"] for r in label["pairs"]])
        depth_rows.append(obs)
        by_episode.setdefault(window["episode_index"],[]).extend((visual-target).abs().cpu().tolist())
    path = out/f"validation_{number}.json"
    write(path,dict(action_windows=actions,action_mae=mean(r["mae"] for r in actions),
                    first_four=mean(r["first_four"] for r in actions),wrist_depth=depth_rows,
                    wrist_log_depth_abs_error=mean(mean(x) for x in by_episode.values())))
    return path


def run():
    assert_training_allowed()
    device = allocation()
    assert "H100" in torch.cuda.get_device_name().upper()
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    plan = checked()
    job = os.environ["SLURM_JOB_ID"]
    assert read(OUT/"submission.json")["training_job"]==job
    out = OUT/f"GPU_{job}"
    out.mkdir()
    runtime = screen.restore(out/"runtime",screen.checked())
    opt = optimizer(runtime)
    base = plan["checkpoint"]
    assert load(base["receipt"],runtime,read(plan["anchor_plan"]),opt)["step"]==START
    initial = fingerprint(runtime.model)
    assert initial==base["fingerprint"] and runtime.teacher is None
    train = Windows("train")
    params = [p for p in runtime.e.transformer.parameters() if p.requires_grad]
    project = torch.randn((2048,DIM),generator=torch.Generator().manual_seed(SEED)).cuda()/DIM**.5
    weights = torch.tensor(plan["vision_weight"],device="cuda",dtype=torch.float32)
    start = validate(runtime,plan,out,START,project,weights)
    assert read(start)["action_windows"]==read(NATIVE/"initial.json")["action_windows"]
    weight, calibration = calibrate(runtime,train,plan,project,weights,params)
    assert fingerprint(runtime.model)==initial
    write(out/"calibration.json",dict(coefficient=weight,estimated_on_actual_10k_anchor=True,
                                     original_clean_train_only=True,examples=calibration))
    print("WRIST_DEPTH_MATCHED_START_AND_COEFFICIENT",weight,flush=True)
    train = Windows("train")  # calibration windows are measured separately from optimizer exposure.
    trace = out/"updates.jsonl"
    prefix = json_lines(NATIVE/"updates.jsonl")[:3]
    with trace.open("x",buffering=1) as stream:
        for i,spec in enumerate(plan["schedule"]):
            label = plan["training_labels"][spec["wrist"]] if spec["wrist"] is not None else None
            row = step(runtime,opt,train,spec,label,weight,project,weights,params,i==3)
            if i<3:
                assert all(row[k]==prefix[i][k] for k in ("step","key","action","video")), (row,prefix[i])
            stream.write(json.dumps(row)+"\n")
            update = row["step"]
            if i<4 or (i+1)%100==0:
                print("WRIST_DEPTH_ACTUAL_UPDATE",row,flush=True)
            if update in (10750,12500):
                validate(runtime,plan,out,update,project,weights)
            if update==12500:
                r = save(out/"checkpoint_12500.pt.gz",runtime,opt,update,train.coverage_report(),plan)
                write(out/"checkpoint_12500_receipt.json",r)
    final = validate(runtime,plan,out,END,project,weights)
    coverage = train.coverage_report()
    assert coverage["split"]=="train" and coverage["unique_episodes"]==308
    receipt = save(out/"checkpoint_15000.pt.gz",runtime,opt,END,coverage,plan)
    current_obs = Windows("validation").get(0)["current"]
    action = runtime.predict_action(current_obs,29)
    original = state(runtime,opt)
    with torch.no_grad():
        next(p for p in runtime.model.parameters() if p.requires_grad).add_(.01)
        next(iter(opt.state.values()))["exp_avg"].add_(.02)
        torch.rand(3,device="cuda")
    assert load(receipt,runtime,plan,opt)["step"]==END and same_values(state(runtime,opt),original)
    assert np.array_equal(action,runtime.predict_action(current_obs,29))
    write(out/"completed.json",dict(utc=now(),plan=plan["identity_sha256"],job=job,node=device["NodeList"],
         original_clean_only=True,no_teacher_in_policy=True,shared_writes=0,new_updates=END-START,
         updates_sha256=sha(trace),coverage=coverage,coefficient=weight,
         point=dict(step=END,receipt=receipt,fingerprint=fingerprint(runtime.model),full_restore_exact=True,
                    validation=str(final),validation_sha256=sha(final))))


if __name__ == "__main__":
    run()
