"""Separate the first executed actions from the rest of the native FM gradient."""

from argparse import ArgumentParser
from collections import Counter
import os
from pathlib import Path

import numpy as np

from v33.common import ROOT, allocation, digest, now, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v227_clean_metric_geometry.depth import read
from v331_current_spatial_edges import train
from v334_spatial_gradient_check import probe as earlier
from v344_action_safe_spatial import experiment as projection


BASE = Path(__file__).resolve().parent
PLAN = BASE / "plan.json"
ACTION_SOURCE = ROOT / "phase1/vendor/DiT4DiT/DiT4DiT/model/modules/action_model/ActionDiT.py"
COMPONENTS = ("prefix_translation", "prefix_rotation", "prefix_gripper", "remaining_horizon")
REPLAN = 8
SIGN_TOLERANCE = 1e-5


def separate(cotangent, horizon):
    """Mask cotangents at the native decoder without resampling targets or noise."""
    import torch

    assert horizon >= REPLAN and cotangent.shape[-1] >= 7
    assert not bool(cotangent[..., :-horizon, :].count_nonzero())
    assert not bool(cotangent[..., 7:].count_nonzero())
    first = slice(-horizon, -horizon + REPLAN if horizon > REPLAN else None)
    selectors = [(first, slice(0, 3)), (first, slice(3, 6)), (first, slice(6, 7))]
    tail = slice(-horizon + REPLAN, None) if horizon > REPLAN else slice(0, 0)
    selectors.append((tail, slice(0, 7)))
    pieces = []
    for time, axes in selectors:
        part = torch.zeros_like(cotangent)
        part[..., time, axes] = cotangent[..., time, axes]
        pieces.append(part)
    assert torch.equal(sum(pieces), cotangent)
    return pieces


def self_test():
    import torch

    for horizon in (8, 16):
        features = torch.arange(8, dtype=torch.float32).requires_grad_()
        pred = features.to(torch.bfloat16).expand(2, horizon + 1, 8)
        mask = torch.zeros(pred.shape, dtype=torch.bool)
        mask[:, 1:, :7] = True
        loss = pred[mask].float().square().sum()
        cotangent, = torch.autograd.grad(loss, pred, retain_graph=True)
        pieces = separate(cotangent, horizon)
        assert [int(x.count_nonzero()) for x in pieces] == [2*8*2, 2*8*3, 2*8, 2*(horizon-8)*6]
        by_component = [torch.autograd.grad(pred, features, x, retain_graph=True)[0] for x in pieces]
        assert torch.equal(sum(by_component), torch.autograd.grad(loss, features)[0])
    print("CPU exact cotangent and FP32 parameter-gradient decomposition passed", flush=True)


def freeze():
    old = earlier.checked()
    base = train.checked()
    assert old["source_train_plan"] == base["identity_sha256"]
    assert len(old["original_clean_training_windows"]) == 30
    assert all(r["window"]["split"] == "train" for r in old["original_clean_training_windows"])
    files = (Path(__file__), BASE / "GPU.sbatch", BASE / "CPU.sbatch", earlier.PLAN,
             train.PLAN, Path(projection.__file__), Path(train.__file__),
             ACTION_SOURCE)
    p = dict(utc=now(), source_plan=old["identity_sha256"], components=COMPONENTS,
             execution_prefix=REPLAN, source_sha256={str(f): sha(f) for f in files},
             stages=[10000, 10750],
             metric="Signed normalized dot product after original aggregate-action projection in AdamW variance geometry",
             negative_cosine_below=-SIGN_TOLERANCE,
             no_updates=True, original_clean_only=True, development_outcomes_not_used_in_sample_selection=True)
    p["identity_sha256"] = digest(p)
    assert not PLAN.exists()
    write(PLAN, p)


def checked():
    p = read(PLAN)
    assert p["identity_sha256"] == digest({k: v for k, v in p.items() if k != "identity_sha256"})
    assert all(sha(f) == h for f, h in p["source_sha256"].items())
    return p


def norms_and_discrepancy(total, separated):
    import torch

    errors, values = [], []
    for direct, *pieces in zip(total, *separated, strict=True):
        if direct is None:
            assert all(piece is None for piece in pieces)
            continue
        extra = sum(piece.float() for piece in pieces if piece is not None) - direct.float()
        errors.append(extra.square().sum())
        values.append(direct.float().square().sum())
    return float((torch.stack(errors).sum() / torch.stack(values).sum()).sqrt())


def gradient_report(total, groups, aux, variance, eps):
    def normal(gradient):
        return tuple(None if a is None else a / (v.sqrt() + eps)
                     for a, v in zip(gradient, variance, strict=True))

    def score(direction, update):
        size = (projection.dot(direction, direction) * projection.dot(update, update)) ** .5
        return projection.dot(direction, update) / size if size else None

    normal_total = normal(total)
    limited, before, after, coefficient = projection.project(aux, normal_total)
    assert after >= -1e-6 * max(
        (projection.dot(limited, limited) * projection.dot(normal_total, normal_total)) ** .5,
        abs(before), 1e-12)
    result = {}
    for label, grads in zip(("total", *COMPONENTS), (total, *groups), strict=True):
        vector = normal(grads)
        result[label] = dict(before=score(vector, aux), after=score(vector, limited))
    return dict(aggregate_projection_applied=coefficient > 0, cosines=result)


def inspect(rt, item, index, teacher, params, variance, eps, coefficient):
    import torch

    captured = []
    handle = rt.model.action_model.native.action_decoder.register_forward_hook(
        lambda _module, _inputs, value: captured.append(value))
    try:
        fm, memory = train.actor_memory(rt, item, index)
    finally:
        handle.remove()
    assert len(captured) == 1
    pred = captured[0]
    assert pred.shape[1] >= item["actions"].shape[0]
    cotangent, = torch.autograd.grad(fm, pred, retain_graph=True)
    pieces = separate(cotangent, item["actions"].shape[0])
    total = torch.autograd.grad(fm, params, allow_unused=True, retain_graph=True)
    groups = [torch.autograd.grad(pred, params, part, allow_unused=True, retain_graph=True)
              for part in pieces]
    loss, _ = train.objective.spatial_loss(memory, teacher(item["current"]))
    auxiliary = torch.autograd.grad(coefficient * loss, params, allow_unused=True)
    error = norms_and_discrepancy(total, groups)
    row = gradient_report(total, groups, auxiliary, variance, eps)
    row.update(relative_bf16_decomposition_error=error, action_horizon=item["actions"].shape[0],
               action_loss=float(fm.detach()))
    return row


def run():
    import torch
    from v6.data import Windows
    from v67_arps.utils import fingerprint
    from v92_checkpoint_io.checkpoint import load
    from v124_future_noise_medoid import screen
    from v168_clean_object_motion_alignment.qualify import optimizer

    node = allocation()
    assert "H100" in torch.cuda.get_device_name().upper()
    torch.set_num_threads(6)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    p, old, base = checked(), earlier.checked(), train.checked()
    assert p["source_plan"] == old["identity_sha256"]
    out = BASE / f"GPU_{os.environ['SLURM_JOB_ID']}"
    out.mkdir()
    target = train.teacher_model()
    rt = screen.restore(out / "runtime", screen.checked())
    opt = optimizer(rt)
    params = [w for w in rt.e.transformer.parameters() if w.requires_grad]
    eps, = {group["eps"] for group in opt.param_groups}
    dataset = Windows("train")
    stages = [(10000, base["checkpoint"]["receipt"], read(base["anchor_plan"])),
              (10750, old["checkpoint"], base)]
    results = {}
    for step, receipt, plan in stages:
        assert load(receipt, rt, plan, opt)["step"] == step
        frozen = fingerprint(rt.model)
        variance = tuple(opt.state[w]["exp_avg_sq"] for w in params)
        rows = []
        for r in old["original_clean_training_windows"]:
            item = dataset.at(r["window"])
            assert item["key"] == r["key"] and item["split"] == "train"
            rt.train_mode()
            row = inspect(rt, item, r["index"], target, params, variance, eps, old["weight"])
            rows.append(dict(window=r["window"], key=r["key"], **row))
            if len(rows) in (1, 10, 20, 30):
                print("ACTUAL_COMPONENT_GRADIENT", step, len(rows), row["relative_bf16_decomposition_error"], flush=True)
        assert fingerprint(rt.model) == frozen and all(w.grad is None for w in rt.model.parameters())
        results[str(step)] = dict(checkpoint=receipt["sha256"], rows=rows)
    write(out / "completed.json", dict(utc=now(), plan=p["identity_sha256"], node=node["NodeList"],
                                       results=results, training_updates=0, new_rollouts=0, plus_inputs=0))


def audit(job):
    slurm_done(job)
    path = BASE / f"GPU_{job}/completed.json"
    p, old, report = checked(), earlier.checked(), read(path)
    assert report["plan"] == p["identity_sha256"] and report["training_updates"] == report["plus_inputs"] == report["new_rollouts"] == 0
    assert set(report["results"]) == set(map(str, p["stages"]))
    summary = {}
    for step, result in report["results"].items():
        rows = result["rows"]
        assert [(r["window"], r["key"]) for r in rows] == [
            (r["window"], r["key"]) for r in old["original_clean_training_windows"]]
        errors = np.array([r["relative_bf16_decomposition_error"] for r in rows])
        assert np.isfinite(errors).all()
        # Count all points and report decomposition error. The threshold is diagnostic, never a sample filter.
        groups = {}
        for group in ("total", *COMPONENTS):
            entry = [r["cosines"][group] for r in rows]
            paired = [(r["before"], r["after"]) for r in entry if r["after"] is not None]
            assert all(a is not None for a, b in paired) and np.isfinite(paired).all()
            negative = {k: sum(x[i] < -SIGN_TOLERANCE for x in paired) for i, k in enumerate(("before", "after"))}
            groups[group] = dict(nonzero_pairs=len(paired), negative=negative,
                                 median_after=float(np.median([b for a, b in paired])) if paired else None)
        summary[step] = dict(cases=len(rows), component=groups,
                             horizon_counts=dict(Counter(r["action_horizon"] for r in rows)),
                             projected=sum(r["aggregate_projection_applied"] for r in rows),
                             gradient_error_median=float(np.median(errors)), gradient_error_max=float(errors.max()))
    dst = BASE / "verified.json"
    assert not dst.exists()
    write(dst, dict(utc=now(), source_sha256=sha(path), plan=p["identity_sha256"], gpu_job=job,
                    summary=summary, no_training_or_new_rollouts=True))
    print(summary, flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("test", "freeze", "run", "audit"))
    parser.add_argument("args", nargs="*")
    args = parser.parse_args()
    {"test": self_test, "freeze": freeze, "run": run, "audit": audit}[args.stage](*args.args)
