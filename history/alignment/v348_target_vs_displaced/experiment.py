"""Qualify a task-local DINOv3 loss against an equal-weight displaced control."""

from argparse import ArgumentParser
from functools import partial
import os
from pathlib import Path
import subprocess
from unittest.mock import patch

import numpy as np
import torch

from v33.common import now, sha, write
from v6.data import Windows
from v216_contact_direct.live_readback import json_lines
from v227_clean_metric_geometry.depth import read
from v331_current_spatial_edges import train
from v333_dinov3_spatial_edges import experiment as dinov3
from v335_spatial_video_gradient_cap import experiment as cap
from v344_action_safe_spatial import experiment as projection
from v346_target_neighborhood_alignment import regions

from . import schedule


def update(runtime, opt, data, main, teacher, weight, enabled, inspect=False, *,
           aux_data, auxiliary_stream, masks, arm_index):
    index = main["index"]
    item = data.at(main["window"])
    assert item["split"] == "train" and item["key"] == main["key"]
    runtime.train_mode()
    opt.zero_grad(set_to_none=True)
    action, _ = train.actor_memory(runtime, item, index)
    action.backward()
    spec = auxiliary_stream.get(index)
    assert enabled or spec is None
    auxiliary = measurement = geometry = None
    if spec is not None:
        video_parameters = [p for p in runtime.e.transformer.parameters() if p.requires_grad]
        bridge = [p for p in runtime.model.action_model.bridge.parameters() if p.requires_grad]
        assert video_parameters and bridge
        eps, = {group["eps"] for group in opt.param_groups}
        with torch.no_grad():
            normals = tuple(None if p.grad is None else p.grad.detach() / (opt.state[p]["exp_avg_sq"].sqrt() + eps)
                            for p in video_parameters)
    video = None
    if item["future_valid"].all():
        loss = runtime.video_training_pass(item["current"], item["future_rgb"], 110000 + index)
        loss.backward()
        video = float(loss.detach())
    if spec is not None:
        local = aux_data.at(spec["window"])
        current = local["current"]
        assert local["split"] == "train" and local["current_index"] == spec["window"]["frame"]
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            hidden, meta = runtime.action_conditioning_pass(current, 346000 + index)
            assert not meta["GT_future_in_condition"] and meta["camera_order"] == ["external", "wrist"]
            memories = runtime.memories(hidden, current)
            mask_pair = regions.weights(masks[spec["mask"]])
            auxiliary = regions.losses(memories, teacher(current), mask_pair)[arm_index].mean()
            watch = memories if inspect else ()
            g = torch.autograd.grad(weight * auxiliary, [*watch, *video_parameters, *bridge], allow_unused=True)
        if inspect:
            support = train.objective.gradient_support(g[:len(watch)])
        g = g[len(watch):]
        raw = g[:len(video_parameters)]
        other = g[len(video_parameters):]
        adjusted, pre, post, coefficient = projection.project(raw, normals)
        ordinary = train.norms([p.grad for p in video_parameters])
        raw_norm = train.norms(raw)
        projected_norm = train.norms(adjusted)
        scale = cap.group_cap(ordinary, projected_norm)
        applied = scale * projected_norm
        dot_tolerance = 1e-6 * max(raw_norm * projection.dot(normals, normals)**.5, 1e-12)
        assert np.isfinite([pre, post, applied]).all() and post >= -dot_tolerance
        assert applied <= .25 * ordinary + 1e-8
        with torch.no_grad():
            for group, gradients, factor in ((video_parameters, adjusted, scale), (bridge, other, 1.)):
                for p, h in zip(group, gradients, strict=True):
                    if h is not None:
                        if p.grad is None:
                            p.grad = h.detach() * factor
                        else:
                            p.grad.add_(h, alpha=factor)
        geometry = dict(auxiliary_key=local["key"], index=spec["mask"], before=pre, after=post,
                        tolerance=dot_tolerance, coefficient=coefficient, ordinary=ordinary,
                        raw=raw_norm, projected=projected_norm, applied=applied,
                        bridge_auxiliary=train.norms(other))
        if inspect:
            assert applied > 0
            measurement = dict(video_lora=applied, current_cells=support, future_direct_zero=True)
    clipped = torch.nn.utils.clip_grad_norm_([p for p in runtime.model.parameters() if p.requires_grad], 1.)
    assert torch.isfinite(clipped) and torch.isfinite(action)
    opt.step()
    return dict(step=index+1, key=item["key"], action=float(action.detach()), video=video,
                spatial=None if auxiliary is None else float(auxiliary.detach()),
                gradient=measurement, region=geometry)


def smoke():
    arm_index = int(os.environ["SLURM_ARRAY_TASK_ID"])
    arm = schedule.ARMS[arm_index]
    plan = schedule.PLANS / f"{arm}.json"
    with patch.multiple(train, BASE=schedule.BASE, PLAN=plan, teacher_model=dinov3.teacher):
        p = train.checked()
        assert p["region"] == arm
        test = p["nominal_calibration"]
        with np.load(schedule.COVERAGE, allow_pickle=False) as archive:
            masks = archive["coverage"]
        assert masks.shape == (1250, 2, 14, 14) and masks.dtype == np.uint16
        step = partial(update, aux_data=Windows("train"), arm_index=arm_index, masks=masks,
                       auxiliary_stream={spec["index"]: spec for spec in p["auxiliary_stream"]})
        with patch.multiple(train, step=step, calibrate=lambda *_: (test["weight"], test["ratios"])):
            train.run("smoke")


def verify(array):
    records = subprocess.check_output(
        ["sacct", "-X", "-n", "-P", "-j", array, "-o", "JobID,JobIDRaw,State,ExitCode"],
        text=True).splitlines()
    jobs = {job: raw for job, raw, state, code in map(lambda line: line.split("|"), records)
            if state == "COMPLETED" and code == "0:0"}
    results, sources, traces = {}, {}, {}
    for i, arm in enumerate(schedule.ARMS):
        job = jobs[f"{array}_{i}"]
        directory = schedule.BASE / f"GPU_{job}_smoke"
        plan_file = schedule.PLANS / f"{arm}.json"
        with patch.object(train, "PLAN", plan_file):
            p = train.checked()
        finished = directory / "completed.json"
        receipt = read(finished)
        assert receipt["plan"] == p["identity_sha256"] and receipt["actual_updates"] == 16
        assert receipt["restore_exact"] and receipt["only_original_clean"] and receipt["no_teacher_in_policy"]
        point = receipt["point"]["receipt"]
        assert sha(point["path"]) == point["sha256"]
        trace = directory / "updates.jsonl"
        rows = json_lines(trace)
        assert sha(trace) == receipt["trace_sha256"] and len(rows) == 16
        expected = {s["index"] + 1: s for s in p["auxiliary_stream"][:4]}
        active = [r for r in rows if r["region"] is not None]
        assert [r["step"] for r in active] == list(expected)
        assert rows[3]["gradient"]["future_direct_zero"] and rows[3]["gradient"]["video_lora"] > 0
        for row in active:
            g = row["region"]
            spec = expected[row["step"]]
            w = spec["window"]
            assert g["index"] == spec["mask"] and g["auxiliary_key"] == f"episode{w['episode_index']}:frame{w['frame']}"
            assert g["applied"] <= g["ordinary"] * .25 + 1e-8 and g["after"] >= -g["tolerance"]
        results[arm] = dict(job=job, step=receipt["point"]["step"], fingerprint=receipt["point"]["fingerprint"],
                            actual_updates=16, auxiliary_updates=4, projection_calls=sum(r["region"]["coefficient"] > 0 for r in active),
                            checkpoint=point)
        sources.update({str(path): sha(path) for path in (finished, plan_file, trace)})
        traces[arm] = rows
    first, second = [traces[a] for a in schedule.ARMS]
    assert [(r["step"], r["key"]) for r in first] == [(r["step"], r["key"]) for r in second]
    assert all(a[k] == b[k] for a, b in zip(first[:4], second[:4], strict=True) for k in ("action", "video"))
    assert len({r["fingerprint"] for r in results.values()}) == 2
    destination = schedule.BASE / "verified_smoke.json"
    assert not destination.exists()
    write(destination, dict(utc=now(), original_clean_only=True, direct_future_gradient_zero=True,
                            compared_auxiliary_same_frames=True, arms=results, sources=sources))
    print("REGIONAL_MATCHED_REAL_SMOKES", results, flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "smoke", "verify"))
    parser.add_argument("job", nargs="?")
    args = parser.parse_args()
    if args.stage == "prepare":
        schedule.prepare()
    elif args.stage == "smoke":
        smoke()
    else:
        verify(args.job)
