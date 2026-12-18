"""Remove a locally adverse action component from capped spatial supervision."""

from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from v33.common import digest, now, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v216_contact_direct.live_readback import json_lines
from v227_clean_metric_geometry.depth import read
from v331_current_spatial_edges import train
from v335_spatial_video_gradient_cap import experiment as capped


BASE = Path(__file__).resolve().parent
PLAN = BASE / "plan.json"
FROZEN = BASE.parent / "v334_spatial_gradient_check"


def prepare():
    train.assert_training_allowed()
    candidate = read(capped.PLAN)
    assert candidate["identity_sha256"] == digest({k: v for k, v in candidate.items() if k != "identity_sha256"})
    assert all(sha(path) == h for path, h in candidate["sources"].items())
    assert candidate["original_clean_only"] and candidate["no_plus_in_fit_or_selection"]
    slurm_done("7233282")
    evidence = FROZEN / "verified.json"
    archive = FROZEN / "GPU_7233281/completed.json"
    diagnostic = read(evidence)
    assert sha(archive) == diagnostic["source_sha256"]
    negative = {}
    for step, rows in diagnostic["rows"].items():
        assert len(rows) == 30
        negative[step] = sum(row["stats"]["video_lora"]["weighted_projected_aux"] < 0 for row in rows)
    assert negative == {"10000": 14, "10750": 21} and diagnostic["no_plus"]
    inputs = (Path(__file__), BASE / "GPU.sbatch", BASE / "CPU.sbatch", capped.PLAN, evidence, archive)
    p = {k: v for k, v in candidate.items() if k not in ("identity_sha256", "utc", "intervention", "sources")}
    p.update(utc=now(), matched_capped_plan=candidate["identity_sha256"], authorized_smoke_updates=16,
             intervention="project out negative clean action alignment under frozen AdamW variance on video LoRA, then same norm cap",
             exact_change_scope="video LoRA auxiliary gradient only", motivation_negative_action_pairs=negative,
             sources={**candidate["sources"], **{str(f): sha(f) for f in inputs}})
    p["identity_sha256"] = digest(p)
    assert not PLAN.exists()
    write(PLAN, p)


def dot(left, right):
    parts = [(a * b).sum() for a, b in zip(left, right, strict=True) if a is not None and b is not None]
    return float(torch.stack(parts).sum()) if parts else 0.


@torch.no_grad()
def project(auxiliary, action_normal):
    """Euclidean projection into the nonnegative frozen-preconditioner half-space."""
    before = dot(auxiliary, action_normal)
    length2 = dot(action_normal, action_normal)
    coefficient = -before / length2 if before < 0 and length2 else 0.
    output = auxiliary
    if coefficient:
        output = tuple(a if n is None else n * coefficient if a is None else torch.add(a, n, alpha=coefficient)
                       for a, n in zip(auxiliary, action_normal, strict=True))
    return output, before, dot(output, action_normal), coefficient


def step(runtime, opt, data, row, targets, weight, enabled, inspect=False):
    index = row["index"]
    item = data.at(row["window"])
    assert item["split"] == "train" and item["key"] == row["key"]
    runtime.train_mode()
    opt.zero_grad(set_to_none=True)
    action, memories = train.actor_memory(runtime, item, index)
    action.backward(retain_graph=enabled)
    auxiliary = gradient = geometry = None
    if enabled:
        video_params = [p for p in runtime.e.transformer.parameters() if p.requires_grad]
        bridge = [p for p in runtime.model.action_model.bridge.parameters() if p.requires_grad]
        assert video_params and bridge
        groups = {group["eps"] for group in opt.param_groups}
        assert len(groups) == 1
        eps = groups.pop()
        with torch.no_grad():
            normals = tuple(None if p.grad is None else p.grad.detach() /
                            (opt.state[p]["exp_avg_sq"].sqrt() + eps) for p in video_params)
        auxiliary, _ = train.objective.spatial_loss(memories, targets(item["current"]))
        checked = memories if inspect else ()
        parts = torch.autograd.grad(weight * auxiliary, [*checked, *video_params, *bridge], allow_unused=True)
        video_aux = parts[len(checked):len(checked) + len(video_params)]
        bridge_aux = parts[len(checked) + len(video_params):]
        projected, before, after, coefficient = project(video_aux, normals)
        if inspect:
            support = train.objective.gradient_support(parts[:len(checked)])
    video = None
    if item["future_valid"].all():
        regular_video = runtime.video_training_pass(item["current"], item["future_rgb"], 110000 + index)
        regular_video.backward()
        video = float(regular_video.detach())
    if enabled:
        ordinary = train.norms([p.grad for p in video_params])
        raw = train.norms(video_aux)
        projected_norm = train.norms(projected)
        scale = capped.group_cap(ordinary, projected_norm)
        tolerance = 1e-6 * max(raw * dot(normals, normals)**.5, 1e-12)
        assert np.isfinite([raw, ordinary, before, after, coefficient, projected_norm]).all()
        assert after >= -tolerance and projected_norm <= raw * (1 + 1e-6) + 1e-12
        with torch.no_grad():
            for group, gradients, factor in ((video_params, projected, scale), (bridge, bridge_aux, 1.)):
                for p, g in zip(group, gradients, strict=True):
                    if g is not None:
                        if p.grad is None:
                            p.grad = g.detach() * factor
                        else:
                            p.grad.add_(g, alpha=factor)
        applied = scale * projected_norm
        geometry = dict(action_inner_before=before, action_inner_after=after, coefficient=coefficient,
                        tolerance=tolerance, ordinary=ordinary, auxiliary_raw=raw, auxiliary_projected=projected_norm,
                        auxiliary_applied=applied, cap_scale=scale)
        if inspect:
            assert applied > 0
            gradient = dict(video_lora=applied, current_cells=support, future_direct_zero=True)
    clip = torch.nn.utils.clip_grad_norm_([p for p in runtime.model.parameters() if p.requires_grad], 1.)
    assert torch.isfinite(clip) and torch.isfinite(action)
    opt.step()
    return dict(step=index + 1, key=item["key"], action=float(action.detach()), video=video,
                spatial=None if auxiliary is None else float(auxiliary.detach()), gradient=gradient, projection=geometry)


def audit(job):
    slurm_done(job)
    with patch.object(train, "PLAN", PLAN):
        p = train.checked()
    out = BASE / f"GPU_{job}_smoke"
    done = out / "completed.json"
    proof = read(done)
    trace = out / "updates.jsonl"
    assert proof["plan"] == p["identity_sha256"] and proof["restore_exact"] and proof["actual_updates"] == 16
    assert proof["only_original_clean"] and proof["no_teacher_in_policy"]
    assert sha(trace) == proof["trace_sha256"]
    checkpoint = proof["point"]["receipt"]
    assert sha(checkpoint["path"]) == checkpoint["sha256"]
    rows = json_lines(trace)
    assert len(rows) == 16
    for r, spec in zip(rows, p["schedule"][:16], strict=True):
        assert (r["step"], r["key"]) == (spec["index"] + 1, spec["key"])
    assert rows[3]["gradient"]["video_lora"] > 0 and rows[3]["gradient"]["future_direct_zero"]
    geometry = [r["projection"] for r in rows[3:]]
    clips = 0
    for g in geometry:
        assert g["action_inner_after"] >= -g["tolerance"]
        assert g["auxiliary_applied"] <= capped.VIDEO_FRACTION * g["ordinary"] + 1e-8
        assert (g["coefficient"] > 0) == (g["action_inner_before"] < 0)
        clips += int(g["coefficient"] > 0)
    assert all(r["projection"] is None for r in rows[:3])
    dst = BASE / "verified_smoke.json"
    assert not dst.exists()
    write(dst, dict(job=job, actual_updates=16, spatial_updates=len(geometry), projected_updates=clips,
                    original_clean_only=True, teacher_outside_inference=True, optimizer_and_actions_restore=True,
                    checkpoint=checkpoint, sources={str(q): sha(q) for q in (done, trace)}))
    print("INDEPENDENT_PROJECTED_SMOKE", clips, flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "smoke", "audit"))
    parser.add_argument("job", nargs="?")
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare()
    elif args.stage == "audit":
        audit(args.job)
    else:
        with patch.multiple(train, BASE=BASE, PLAN=PLAN, step=step):
            train.run("smoke")
