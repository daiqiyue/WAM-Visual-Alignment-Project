"""Matched clean-only continuation with verified physical placement supervision."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
import re
import sys
from unittest.mock import patch

import numpy as np

from v33.common import ROOT, SHARED, digest, now, sha, write
from v111_scratch_multilayer_head.common import storage_snapshot_lock
from v112_fresh_head_evaluation.budget import used_bytes
from v154_wrist_metric_correspondence.storage import EVAL_BYTES, TRAIN_BYTES
from v166_clean_object_motion_readout.probe import slurm_done
from v227_clean_metric_geometry.depth import read
from v229_wrist_depth_policy import prepare as matched
from v256_completed_geometry_capacity import resume
from v263_wrist_mass_preserving import development as mass
from v276_expert_release_waypoint import readout
from v278_registered_placement_readout import readout as registered
from v280_release_action_alignment import qualify as loss
from v281_object_placement_alignment import qualify as evidence


BASE = Path(__file__).resolve().parent
OUT = BASE / "production"
PLAN = OUT / "plan.json"
CAPACITY = BASE / "completed_allowances.json"
ASSETS = SHARED / "assets/cosmos_visual_alignment" / BASE.name
ARM = "registered_object_placement"
OLD = {
    "v237_grip_relative_surface": ("grip_surface_remaining_bytes", "evaluation"),
    "v242_grip_surface_orientation": ("orientation_remaining_bytes", "evaluation"),
    "v253_dino_wrist_action_bias": ("v253_remaining_bytes", ""),
    "v259_gallery_attention": ("first_gallery_remaining", "evaluation"),
}


def finished_receipts(name):
    directory = BASE.parent / name / "development"
    dispatch_path, plan_path = (directory / n for n in ("dispatch.json", "plan.json"))
    d, p = map(read, (dispatch_path, plan_path))
    assert d["status"] == "both_fixed_endpoints_independently_verified"
    assert set(d["jobs"]) == set(map(str, range(7)))
    files, scores = [dispatch_path, plan_path], []
    for i in range(7):
        path = directory / f"verified_shard{i}.json"
        shard = read(path)
        assert str(shard["job"]) == d["jobs"][str(i)] and shard["eval_plan_sha256"] == p["identity_sha256"]
        assert len(shard["rows"]) == 20
        scores.extend(r["case_id"] for r in shard["rows"])
        files.append(path)
    assert len(set(scores)) == len(scores) == 140 and scores == p["cases"]
    jobs = {d["cpu_job"], *d["jobs"].values()}
    resume.validate_terminal(jobs)
    return files, sorted(jobs)


def freeze_allowances():
    assert not CAPACITY.exists()
    sources = {str(f): sha(f) for f in (Path(__file__), mass.CAPACITY, resume.PLAN)}
    credits = {}
    for name, (field, phase) in OLD.items():
        files, jobs = finished_receipts(name)
        path = ASSETS.parent / name / phase
        measured = used_bytes(path)
        assert 0 < measured < EVAL_BYTES
        credits[name] = dict(field=field, path=str(path), unused=EVAL_BYTES - measured, verified_jobs=jobs)
        sources.update({str(f):sha(f) for f in files})
    p = dict(utc=now(), actual_files_preserved=True, only_completed_evaluation_reservations=True,
             sources=sources, credits=credits)
    p["identity_sha256"] = digest(p)
    write(CAPACITY, p)
    print("PLACEMENT_CAPACITY_CREDITS", {k:x["unused"] for k,x in credits.items()}, flush=True)


def capacity():
    """Carry forward the current mass and gallery accounting with verified credits."""
    p = read(CAPACITY)
    assert p["identity_sha256"] == digest({k:v for k,v in p.items() if k!="identity_sha256"})
    assert p["actual_files_preserved"] and all(sha(f)==h for f,h in p["sources"].items())
    state = mass.capacity(read(resume.PLAN), "target")
    new_credits = {}
    for name, item in p["credits"].items():
        resume.validate_terminal(set(item["verified_jobs"]))
        live = max(0,EVAL_BYTES - used_bytes(Path(item["path"])))
        new_credits[name] = min(item["unused"],live,state[item["field"]])
    mass_reserved = max(0,EVAL_BYTES-used_bytes(mass.DESTINATION))
    forecast = state["projected_bytes"] + mass_reserved - sum(new_credits.values())
    state.update(verified_finished_eval_credits=new_credits, mass_remaining=mass_reserved,
                 pre_credit_placement_projection=state["projected_bytes"], projected_bytes=forecast)
    state["admitted"] = (not state["unregistered_project_writers"] and
                         state["allocated_unique_inode"] <= state["limit"] and forecast <= state["limit"])
    return state


def checked():
    p = read(PLAN)
    assert p["identity_sha256"] == digest({k:v for k,v in p.items() if k != "identity_sha256"})
    assert p["original_clean_only"] and all(sha(f) == h for f,h in p["sources"].items())
    return p


def freeze():
    from v107_action_key_main.common import assert_training_allowed

    assert_training_allowed()
    assert not PLAN.exists() and re.fullmatch("[a-z_]+",ARM)
    if not CAPACITY.exists():
        freeze_allowances()
    old = matched.checked()
    anchor = read(evidence.PLAN)
    gradient = evidence.BASE/"verified.json"
    audit = read(gradient)
    gpu_job,audit_job = (evidence.BASE/"submission.txt").read_text().splitlines()
    for job in (gpu_job,audit_job):
        slurm_done(job)
    proof = evidence.BASE/f"GPU_{gpu_job}/completed.json"
    assert audit["status"] == "completed" and audit["no_new_policy_updates"]
    assert audit["plan"] == anchor["identity_sha256"] and audit["source"] == sha(proof)
    assert audit["examples"] == anchor["probe_count"] == 19
    assert anchor["source_checkpoint"] == old["checkpoint"]
    targets = read(registered.TARGETS)
    assert targets["original_clean_only"] and targets["physical_registration"]
    ro = read(registered.PLAN)
    assert targets["plan"] == ro["identity_sha256"]
    split = {x["episode_index"]: (x["split"],x["task_index"]) for x in read(ROOT/"dataset_split_v3.json")["episodes"]}
    partition = defaultdict(list)
    for row in targets["rows"]:
        w = row["window"]
        assert split[w["episode_index"]] == (w["split"],w["task_index"])
        partition[w["split"]].append(dict(window=w, design=readout.parts(row)["proprio"].tolist(), target=row["target_m"]))
    train, valid = (partition[s] for s in ("train","validation"))
    assert [len(x) for x in (train,valid)] == [340,68]
    train_episodes = {r["window"]["episode_index"] for r in train}
    assert len(train_episodes) == 129 and not train_episodes & {r["window"]["episode_index"] for r in valid}
    order = matched.label_order(train)
    by_window = {(r["window"]["episode_index"],r["window"]["frame"]):i for i,r in enumerate(train)}
    ranks = [by_window[r["window"]["episode_index"],r["window"]["frame"]] for r in order]
    assert len(set(ranks)) == len(ranks) == len(train)
    schedule = [dict(r,wrist=ranks[(i//4)%len(ranks)] if i%4==3 else None) for i,r in enumerate(old["schedule"])]
    seen = [r["wrist"] for r in schedule if r["wrist"] is not None]
    assert len(schedule) == 5000 and len(seen) == 1250 and set(seen) == set(ranks)
    assert len({r["window"]["episode_index"] for r in schedule})==308
    sources = (Path(__file__), CAPACITY, evidence.PLAN, gradient, proof, registered.TARGETS, registered.PLAN,
               matched.PLAN, Path(loss.__file__), ROOT/"dataset_split_v3.json",
               *(BASE/f for f in ("ADMIT_CPU.sbatch","TRAIN_GPU.sbatch","DEVELOPMENT_CPU.sbatch","DEVELOPMENT_GPU.sbatch")))
    p = {k: old[k] for k in ("checkpoint","anchor_plan","control","validation_indices","cases","protocol")}
    weight = float(audit["fixed_auxiliary_weight"])
    assert 0 < weight <= 1
    p.update(utc=now(), arm=ARM, original_clean_only=True, no_plus_fit=True, schedule=schedule, training_labels=train,
             held_labels=valid, auxiliary_weight=weight, gradient_qualification=read(proof)["rows"],
             vision_weight=np.concatenate([np.asarray(r).ravel() for r in anchor["frozen_readout"]]).tolist(),
             new_updates=5000, endpoint=15000, maximum_shared_reservation=TRAIN_BYTES+EVAL_BYTES,
             sources={str(f):sha(f) for f in sources})
    with storage_snapshot_lock():
        state = capacity()
        forecast = state["projected_bytes"]+TRAIN_BYTES+EVAL_BYTES
        write(OUT/"capacity_at_admission.json",dict(utc=now(),baseline=state,projected_bytes=forecast))
        assert state["admitted"] and forecast <= state["limit"], forecast
        p["identity_sha256"] = digest(p)
        write(PLAN,p)
    print("PLACEMENT_MATCHED_PLAN", p["identity_sha256"], weight, forecast, flush=True)


def label_seed(window):
    return 276000 + 2000*window["episode_index"] + window["frame"]


def inputs(label,device):
    import torch
    design = torch.as_tensor(label["design"],device=device,dtype=torch.float32)
    target = torch.as_tensor(label["target"],device=device,dtype=torch.float32)
    return None,design,target


def auxiliary(memory,project,view,tiles,design,weights,target):
    assert tiles is None and view == 1
    width = design.numel()+256
    mean, scale, ybar, matrix = weights.split((width,width,3,3*width))
    return loss.objective(memory,project,design,(mean,scale,ybar,matrix.reshape(width,3)),target)[0]


def current_support(gradient, view, tiles):
    import torch

    assert view == 1 and tiles is None and gradient.shape == (1,784,2048)
    assert torch.isfinite(gradient).all() and not torch.count_nonzero(gradient[0,392:])
    count = int(gradient[0,:392].ne(0).any(dim=-1).sum())
    assert count == 392
    return count


def reference_calibration(runtime,dataset,plan,projection,weights,params):
    rows = plan["gradient_qualification"]
    assert len(rows)==19 and all(r["future_gradient_zero"] for r in rows)
    return plan["auxiliary_weight"],rows


def validate(runtime, plan, out, number, projection, weights):
    import torch
    from v6.data import Windows
    from v168_clean_object_motion_alignment.qualify import current
    from v218_proprio_memory_projection.screen import losses

    runtime.model.eval()
    held = Windows("validation")
    actions, points = [], []
    by_episode = defaultdict(list)
    with torch.no_grad():
        for index in plan["validation_indices"]:
            item = held.get(index)
            command = runtime.predict_action(item["current"],168000+index)
            mae, first = losses(runtime,command,item)
            actions.append(dict(key=item["key"],mae=mae,first_four=first))
        for row in plan["held_labels"]:
            window = row["window"]
            assert window["split"]=="validation"
            mem = current(runtime,held.at(window),label_seed(window))
            _, design, target = inputs(row, mem.device)
            width = design.numel()+256
            mean, scale, ybar, matrix = weights.split((width,width,3,3*width))
            _, vector = loss.objective(mem,projection,design,(mean,scale,ybar,matrix.reshape(width,3)),target)
            mm = float((vector-target).norm()*1000)
            by_episode[window["episode_index"]].append(mm)
            points.append(dict(window=window,target=target.cpu().tolist(),prediction=vector.cpu().tolist(),error_mm=mm))
    path = out/f"validation_{number}.json"
    write(path,dict(action_windows=actions,action_mae=float(np.mean([r["mae"] for r in actions])),
         first_four=float(np.mean([r["first_four"] for r in actions])),
         placement_mm=float(np.mean([np.mean(x) for x in by_episode.values()])), placement=points))
    return path


def preflight(plan):
    import torch

    assert not torch.cuda.is_available()
    loss.fixture()
    g = torch.Generator().manual_seed(282)
    memory = torch.randn(1,784,2048, generator=g,requires_grad=True)
    project = torch.randn(2048,32,generator=g)/32**.5
    tiles, design, target = inputs(plan["training_labels"][0],"cpu")
    coeff = torch.tensor(plan["vision_weight"])
    gradient, = torch.autograd.grad(auxiliary(memory,project,1,tiles,design,coeff,target),memory)
    assert current_support(gradient,1,tiles)==392
    print("PLACEMENT_PRODUCTION_CPU_OK",flush=True)


def train():
    from v229_wrist_depth_policy import train as template

    with patch.multiple(template,OUT=OUT,checked=checked,inputs=inputs,auxiliary=auxiliary,
                        validate=validate,calibrate=reference_calibration,permitted_support=current_support,
                        depth_seed=label_seed,DIM=32,SEED=27601):
        template.run()


def development(shard):
    from v237_grip_relative_surface import production as template

    keys = ("BASE","OUT","PLAN","ARM","ASSETS","capacity","checked")
    module = sys.modules[__name__]
    with patch.multiple(template,**{k:getattr(module,k) for k in keys}):
        template.development(shard)


if __name__=="__main__":
    a=ArgumentParser(description=__doc__)
    a.add_argument("stage",choices=("admit","train","development"))
    a.add_argument("--shard",type=int,choices=range(7))
    p=a.parse_args()
    if p.stage=="admit":
        from v237_grip_relative_surface import admit

        with patch.multiple(admit,production=sys.modules[__name__],preflight=preflight):
            admit.run()
    elif p.stage=="train":
        train()
    else:
        development(p.shard)
