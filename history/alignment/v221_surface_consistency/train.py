"""Continue the strongest native policy with a clean-only surface consistency loss."""

from collections import defaultdict
import json
import os
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from v6.data import Windows
from v33.common import ROOT, digest, now, sha, write
from v34.verify_training import same_values
from v67_arps.utils import fingerprint
from v92_checkpoint_io.checkpoint import load, save
from v98_native_relation_qualification.qualify import state
from v107_action_key_main.common import assert_training_allowed
from v124_future_noise_medoid import screen as native
from v126_future_noise_consistency.qualify import consistency_loss
from v159_carried_region_alignment.qualify import actor
from v166_clean_object_motion_readout.probe import read, slurm_done
from v168_clean_object_motion_alignment.qualify import optimizer
from v216_contact_direct import live_readback as previous
from v217_visual_proprio_reliability import probe
from v217_visual_proprio_reliability.static_context_population import BASE as LABELS
from v217_visual_proprio_reliability.static_context_screen import replace_values
from v217_visual_proprio_reliability.surface_velocity import decoder_velocity, surface_consistency
from v217_visual_proprio_reliability.surface_velocity_qualification import BASE as CHECKS, group_norm
from v218_proprio_memory_projection.screen import allocation, losses


BASE = Path(__file__).resolve().parent
OUT = BASE / "production"
PLAN = OUT / "plan.json"
START, LAST = 10000, 15000
ARM = "surface_velocity_consistency"


def round_robin(rows):
    by_episode = defaultdict(list)
    for row in rows:
        by_episode[row["episode"]].append(row)
    episodes = sorted(by_episode, key=lambda ep: digest([221, ep]))
    return [by_episode[ep][depth] for depth in range(max(map(len, by_episode.values()), default=0))
            for ep in episodes if depth < len(by_episode[ep])]


def design(schedule, labels):
    labels = sorted(labels, key=lambda row: digest([221, row["episode"], row["frame"], row["view"]]))
    clean = round_robin(labels)
    assert clean and all(row["split"] == "train" for row in clean)
    assert len(schedule) == LAST - START
    plan = []
    for i, row in enumerate(schedule):
        assert row["index"] == START + i
        assert row["window"]["split"] == "train"
        auxiliary = clean[(i // 4) % len(clean)] if i % 4 == 3 else None
        plan.append(dict(index=row["index"], window=row["window"], reference=row["reference"], surface=auxiliary))
    return plan


def freeze():
    assert not PLAN.exists()
    deployment = OUT/"submission.json"
    launched = read(deployment)
    assert all(sha(path) == h for path, h in launched["sources"].items())
    assert launched["training_job"] == os.environ["SLURM_JOB_ID"]
    source = LABELS / "support_manifest.json"
    audit = read(LABELS / "audit_submission.json")
    slurm_done(audit["job"])
    labels = read(source)
    assert labels["identity_sha256"] == digest({k: v for k, v in labels.items() if k != "identity_sha256"})
    assert labels["original_clean_only"] and labels["plan"] == audit["plan"]
    assert all(sha(path) == checksum for path, checksum in labels["source_sha256"].items())
    verification = CHECKS / "independent_qualified.json"
    proof = read(verification)
    slurm_done(proof["job"])
    assert proof["new_training_updates"] == 0 and proof["nonzero_auxiliary_video_gradients"] == proof["cases"] == 8
    match = read(previous.OUT / "plan.json")
    receipt = previous.OUT / "submission.json"
    assert read(receipt)["plan"] == match["identity_sha256"] and match["original_clean_only"] and match["native_784"]
    base = probe.checked()
    assert base["checkpoint"]["step"] == START and base["checkpoint"]["receipt"]["sha256"] == match["parent_10k"]
    schedule = design(match["schedule"], labels["eligible_masks"]["train"])
    assert len({r["window"]["episode_index"] for r in schedule}) == 308
    labeled = round_robin(sorted(labels["eligible_masks"]["train"], key=lambda r: digest([221, r])))
    pick = labeled[:min(32, len({r["episode"] for r in labeled}))]
    held = round_robin(sorted(labels["eligible_masks"]["validation"], key=lambda r: digest([221, r])))
    assert pick and held and len({row["episode"] for row in pick}) == len(pick)
    assert not {r["episode"] for r in pick} & {r["episode"] for r in held}
    files = (Path(__file__), deployment, BASE/"TRAIN_GPU.sbatch", source, verification, Path(surface_consistency.__code__.co_filename),
             Path(actor.__code__.co_filename), previous.OUT/"plan.json", receipt, ROOT/"dataset_split_v3.json", probe.PLAN)
    result = dict(utc=now(), checkpoint=base["checkpoint"], anchor_plan=base["anchor_plan"],
                  matched_plan=match["identity_sha256"], matched_training_array=read(receipt)["training"],
                  clean_validation_indices=match["validation_indices"], label_identity=labels["identity_sha256"],
                  calibration=pick, held=held[:64], schedule=schedule, protocol=match["protocol"], cases=match["cases"],
                  original_clean_only=True, new_updates=LAST-START, shared_writes_during_training=0,
                  sources={str(p):sha(p) for p in files})
    result["identity_sha256"] = digest(result)
    write(PLAN, result)
    return result


def checked():
    p = read(PLAN)
    assert p["identity_sha256"] == digest({k:v for k,v in p.items() if k != "identity_sha256"})
    assert p["original_clean_only"] and all(sha(path) == h for path, h in p["sources"].items())
    return p


def surface_inputs(runtime, dataset, row, seed):
    assert row["split"] == dataset.split
    item = dataset.at(dict(episode_index=row["episode"], frame=row["frame"], task_index=row["task"], split=row["split"]))
    features, meta = runtime.action_conditioning_pass(item["current"], seed)
    assert not meta["GT_future_in_condition"] and meta["camera_order"] == ["external", "wrist"]
    mask = torch.zeros(784, device="cuda", dtype=torch.bool)
    mask[row["work_surface"]] = True
    assert 2 <= int(mask.sum()) <= 32 and not mask.view(2,14,2,14)[1].any()
    return runtime.memories(features, item["current"]), item, mask


def calibrated_weight(ratios):
    ratios = np.asarray(ratios, dtype=np.float64)
    assert len(ratios) and np.isfinite(ratios).all()
    typical, tail = np.percentile(ratios, (50, 95))
    assert typical > 0
    return float(min(.10/typical, .30/tail))


def calibrate(runtime, dataset, settings, params, out):
    rows = []
    runtime.train_mode()
    for j, row in enumerate(settings["calibration"]):
        mem, item, mask = surface_inputs(runtime, dataset, row, 221100+j)
        seed = 221500+j
        fm, _velocity, _noise = decoder_velocity(runtime, mem, item, seed)
        primary = group_norm(torch.autograd.grad(fm, params, allow_unused=True, retain_graph=True))
        aux, _, _ = surface_consistency(runtime, mem, item, seed, mask)
        strength = group_norm(torch.autograd.grad(aux, params, allow_unused=True))
        assert primary > 0
        rows.append(dict(episode=row["episode"], view=row["view"], native=primary, auxiliary=strength, ratio=strength/primary))
    weight = calibrated_weight([row["ratio"] for row in rows])
    write(out/"calibration.json", dict(weight=weight, rows=rows, native_median_ratio=.10, native_p95_ceiling=.30))
    return weight


def step(runtime, opt, train, spec, weight, video):
    i = spec["index"]
    item = train.at(spec["window"])
    assert item["split"] == "train" and item["key"] == spec["reference"]["key"]
    runtime.train_mode()
    opt.zero_grad(set_to_none=True)
    fm, _ = actor(runtime, item, i)
    fm.backward()
    video_value = None
    if item["future_valid"].all():
        video_fm = runtime.video_training_pass(item["current"], item["future_rgb"], 110000+i)
        video_fm.backward()
        video_value = float(video_fm.detach())
    aux, norm = None, None
    if spec["surface"] is not None:
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.manual_seed(310000+i)
            memories, labeled, mask = surface_inputs(runtime, train, spec["surface"], 310000+i)
            aux, _, _ = surface_consistency(runtime, memories, labeled, 410000+i, mask)
            gradients = torch.autograd.grad(weight*aux, video, allow_unused=True)
        norm = group_norm(gradients)
        with torch.no_grad():
            for param, grad in zip(video, gradients, strict=True):
                if grad is not None:
                    if param.grad is None:
                        param.grad = grad.detach()
                    else:
                        param.grad.add_(grad)
    clip = torch.nn.utils.clip_grad_norm_([par for par in runtime.model.parameters() if par.requires_grad], 1.)
    assert torch.isfinite(fm) and torch.isfinite(clip) and (aux is None or torch.isfinite(aux))
    assert norm is None or np.isfinite(norm)
    opt.step()
    return dict(step=i+1, key=item["key"], action=float(fm.detach()), video=video_value,
                auxiliary=None if aux is None else float(aux.detach()), weighted_auxiliary_gradient=norm,
                clip=float(clip))


@torch.no_grad()
def validate(runtime, settings, out, step_number):
    data = Windows("validation")
    runtime.model.eval()
    rows = []
    for index in settings["clean_validation_indices"]:
        item = data.get(index)
        commands = runtime.predict_action(item["current"], 168000+index)
        mae, first = losses(runtime, commands, item)
        rows.append(dict(key=item["key"], mae=mae, first_four=first))
    surfaces = []
    for j, evidence in enumerate(settings["held"]):
        memory, item, mask = surface_inputs(runtime, data, evidence, 522100+j)
        seed = 532100+j
        _, nominal, noise = decoder_velocity(runtime, memory, item, seed)
        other = torch.zeros_like(mask)
        other[evidence["equal_size_control"]] = True
        action_mask = torch.as_tensor(item["action_mask"], device="cuda", dtype=torch.float32)[None]
        divergence = []
        for selected in (mask, other):
            with replace_values(runtime, selected):
                _, edited, edited_noise = decoder_velocity(runtime, memory, item, seed)
            assert all(torch.equal(a,b) for a,b in zip(noise,edited_noise,strict=True))
            divergence.append(float(consistency_loss(edited,nominal,action_mask)))
        surfaces.append(dict(key=item["key"],view=evidence["view"],table=divergence[0],equal_size_control=divergence[1]))
    path = out/f"validation_{step_number}.json"
    write(path, dict(action_windows=rows, action_mae=mean(r["mae"] for r in rows), first_four=mean(r["first_four"] for r in rows),
                     held_surface_windows=surfaces, held_surface_mse=mean(r["table"] for r in surfaces),
                     held_control_mse=mean(r["equal_size_control"] for r in surfaces)))
    return path


def train():
    assert_training_allowed()
    device = allocation(torch)
    assert "H100" in device["model"]
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    settings = checked() if PLAN.exists() else freeze()
    out = OUT/f"GPU_{os.environ['SLURM_JOB_ID']}"
    out.mkdir()
    runtime = native.restore(out/"runtime", native.checked())
    opt = optimizer(runtime)
    base = settings["checkpoint"]
    assert load(base["receipt"],runtime,read(settings["anchor_plan"]),opt)["step"] == START and runtime.teacher is None
    fp = fingerprint(runtime.model)
    assert fp == base["fingerprint"]
    before = validate(runtime, settings, out, START)
    current_match = previous.allocation(settings["matched_training_array"], 0)
    assert current_match is not None
    control_start = previous.OUT/f"GPU_{current_match['job']}_matched_native"/"initial.json"
    assert read(before)["action_windows"] == read(control_start)["action_windows"]
    train = Windows("train")
    video = [p for p in runtime.e.transformer.parameters() if p.requires_grad]
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        weight = calibrate(runtime, train, settings, video, out)
    assert fingerprint(runtime.model) == fp
    control_logs = previous.json_lines(control_start.with_name("updates.jsonl"))[:3]
    assert len(control_logs) == 3
    trace = out/"updates.jsonl"
    with trace.open("x", buffering=1) as stream:
        for j, spec in enumerate(settings["schedule"]):
            row = step(runtime, opt, train, spec, weight, video)
            if j < 3:
                assert all(row[key] == control_logs[j][key] for key in ("step","key","action","video"))
            stream.write(json.dumps(row)+"\n")
            if (j+1)%100 == 0:
                print("SURFACE_ACTUAL_UPDATE", row["step"], flush=True)
            if row["step"] in (10750, 12500):
                validate(runtime, settings, out, row["step"])
            if row["step"] == 12500:
                intermediate = save(out/"checkpoint_12500.pt.gz",runtime,opt,12500,train.coverage_report(),settings)
                write(out/"checkpoint_12500_receipt.json", intermediate)
    end_validation = validate(runtime, settings, out, LAST)
    coverage = train.coverage_report()
    assert coverage["split"] == "train" and coverage["unique_episodes"] == 308
    receipt = save(out/f"checkpoint_{LAST}.pt.gz",runtime,opt,LAST,coverage,settings)
    item = Windows("validation").get(0)["current"]
    original = runtime.predict_action(item, 29)
    reference_state = state(runtime, opt)
    with torch.no_grad():
        next(p for p in runtime.model.parameters() if p.requires_grad).add_(.01)
        next(iter(opt.state.values()))["exp_avg"].add_(.02)
        torch.rand(3,device="cuda")
    assert load(receipt,runtime,settings,opt)["step"] == LAST and same_values(state(runtime,opt),reference_state)
    assert np.array_equal(original, runtime.predict_action(item, 29))
    point = dict(step=LAST, receipt=receipt, fingerprint=fingerprint(runtime.model), full_restore_exact=True,
                 validation=str(end_validation), validation_sha256=sha(end_validation))
    write(out/"completed.json", dict(plan=settings["identity_sha256"],job=os.environ["SLURM_JOB_ID"],device=device,
          original_clean_only=True,no_teacher_in_policy=True,shared_writes=0,new_updates=settings["new_updates"],
          updates_sha256=sha(trace),coverage=coverage,point=point,weight=weight))


if __name__ == "__main__":
    train()
