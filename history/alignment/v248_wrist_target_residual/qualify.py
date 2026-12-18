"""Test clean, cross-fitted DINOv2 wrist localization supervision on native action memory."""

from argparse import ArgumentParser
from collections import defaultdict
import os
from pathlib import Path

import numpy as np

from v33.common import allocation, digest, now, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v182_joint_object_localization.probe import GRID, predict, ridge, visual_design, weight_by_episode
from v227_clean_metric_geometry.depth import read
from v246_pregrasp_target_localization import measure, recover_and_compare as source


BASE = Path(__file__).resolve().parent
PLAN = BASE / "plan.json"
TEACHER_JOB, AUDIT_JOB = "7221536", "7221537"


def residual_fit(states, labels, features, episode):
    """Remove a cross-fitted task/pose/time prior before fitting the image correction."""
    weights = weight_by_episode(episode)
    fold = np.searchsorted(np.unique(episode), episode) % 5
    prior_predictions = np.empty_like(labels)
    for j in range(5):
        own_fold = fold == j
        assert own_fold.any()
        prior = ridge(states[~own_fold], labels[~own_fold], weights[~own_fold], .1)
        prior_predictions[own_fold] = predict(states[own_fold], prior)
    design = visual_design(features).reshape(-1, 192)
    fit = ridge(design, (labels - prior_predictions).reshape(-1,1), np.repeat(weights,196), .25)
    return fit


def wrist_prediction(memory, projection, weight, offset):
    import torch
    from v204_local_foreground_alignment.extract import grids

    centered = torch.as_tensor(GRID - .5, device=memory.device, dtype=torch.float32)
    visual = grids(memory, projection)[1]
    design = torch.cat([visual, visual * centered[:, :1], visual * centered[:, 1:]], dim=-1)
    return design @ weight + offset


def training_target(memory, projection, weight, offset, frozen_map):
    assert not frozen_map.requires_grad
    return (wrist_prediction(memory, projection, weight, offset) - frozen_map).square().mean()


def self_test():
    import torch
    from v228_action_metric_depth.qualify import permitted_support

    rng = torch.Generator().manual_seed(248)
    memory = torch.randn(1,784,2048, generator=rng, requires_grad=True)
    project = torch.randn(2048,64,generator=rng)/8
    weight = torch.randn(192, generator=rng)
    target = torch.randn(196, generator=rng)
    loss = training_target(memory, project, weight, 0., target)
    grad, = torch.autograd.grad(loss, memory)
    assert permitted_support(grad,1,torch.arange(196)) == 196
    print("WRIST_LOCALIZATION_CPU_OK current wrist gradient only", flush=True)


def freeze():
    self_test()
    assert not PLAN.exists()
    slurm_done(TEACHER_JOB)
    slurm_done(AUDIT_JOB)
    original, comparison = source.checked()
    verified_path = source.BASE / "verified_comparison.json"
    verified = read(verified_path)
    assert verified["plan"] == comparison["identity_sha256"] and verified["original_clean_only"]
    held = verified["results"]["dinov2"]["wrist_image"]["localization_px"]
    assert held["visual_minus95"]["proprio_task"][1] < 0 and held["visual_minus95"]["misplaced_visual"][1] < 0
    extraction_path = source.BASE / f"comparison_GPU_{TEACHER_JOB}" / "completed.json"
    extraction = read(extraction_path)
    assert sha(extraction_path) == verified["source_sha256"]
    archive = extraction_path.with_name("train.npz")
    assert sha(archive) == extraction["sources"][str(archive)]
    ids = [i for i,r in enumerate(original["rows"]["train"]) if "wrist_image" in r["views"]]
    rows = [original["rows"]["train"][i] for i in ids]
    with np.load(archive,allow_pickle=False) as data:
        states = data["states"][ids]
        native, teacher = [data[k][ids,1].astype(np.float32) for k in source.SOURCES]
    episodes = np.array([r["window"]["episode_index"] for r in rows])
    assert len(set(episodes)) == 148 and len(rows) == 321
    assert not set(episodes) & {r["window"]["episode_index"] for r in original["rows"]["validation"]}
    points = np.array([r["views"]["wrist_image"]["target"]["center"] for r in rows])
    labels = np.exp(-np.square(points[:, None] - GRID).sum(-1) / (2 * (.65 / 14)**2))
    folds = np.searchsorted(np.unique(episodes), episodes) % 5
    maps = np.empty((len(rows),196))
    fold_counts = {}
    for fold in range(5):
        held_out = folds == fold
        fitting = ~held_out
        assert not set(episodes[fitting]) & set(episodes[held_out])
        model = residual_fit(states[fitting], labels[fitting], teacher[fitting], episodes[fitting])
        maps[held_out] = predict(visual_design(teacher[held_out]).reshape(-1,192), model).reshape(held_out.sum(),196)
        fold_counts[fold] = [len(set(episodes[mask])) for mask in (fitting,held_out)]
    mean, scale, center, weights = residual_fit(states,labels,native,episodes)
    weight = (weights[:,0] / scale)
    offset = float(center[0] - mean @ weight)
    by_task = defaultdict(list)
    for i, row in enumerate(rows):
        by_task[row["window"]["task_index"]].append(i)
    picks = []
    for task, options in sorted(by_task.items()):
        order = sorted(options, key=lambda i:digest([248,task,rows[i]["window"]]))
        picks.append(order[0])
        picks.append(next(i for i in order if episodes[i] != episodes[order[0]]))
    evidence = [dict(window=rows[i]["window"], frozen_teacher_map=maps[i].tolist(),
                     cached_native_grid=native[i].tolist(), excluded_fold=int(folds[i])) for i in picks]
    target_path = BASE / "train_targets.json"
    assert not target_path.exists()
    write(target_path, dict(original_clean_only=True, train_only=True, fitted_without_target_episode=True,
                            rows=[dict(window=row["window"], residual=maps[i].tolist(), excluded_fold=int(folds[i]))
                                  for i, row in enumerate(rows)]))
    paths = (Path(__file__), BASE/"QUALIFY_GPU.sbatch", measure.PLAN, source.PLAN, verified_path, extraction_path,
             archive, target_path)
    plan = dict(utc=now(), original_clean_only=True, native_memory="current wrist, actual first 784-token reader",
                teacher_use="offline spatial residual only; out-of-episode teacher maps fit without scoring labels",
                source_checkpoint=original["checkpoint"], checkpoint_plan=original["checkpoint_plan"],
                native_student_fixed_linear_map=dict(weight=weight.tolist(), offset=offset),
                teacher_fold_counts=fold_counts, training_episodes=len(set(episodes)), training_windows=len(rows),
                gradient_qualification_rows=evidence, sources={str(path):sha(path) for path in paths})
    plan["identity_sha256"] = digest(plan)
    write(PLAN, plan)
    print(plan["identity_sha256"], len(picks), len(by_task), flush=True)


def run():
    import torch
    from v6.data import Windows
    from v67_arps.utils import fingerprint
    from v92_checkpoint_io.checkpoint import load
    from v124_future_noise_medoid import screen
    from v157_clean_carried_regions.probe import assert_reader
    from v159_carried_region_alignment.qualify import actor
    from v204_local_foreground_alignment.extract import grids
    from v228_action_metric_depth.qualify import gradient_metrics, permitted_support

    node = allocation()
    assert "H100" in torch.cuda.get_device_name().upper()
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    plan = read(PLAN)
    assert plan["identity_sha256"] == digest({k:v for k,v in plan.items() if k != "identity_sha256"})
    assert plan["original_clean_only"] and all(sha(p) == h for p,h in plan["sources"].items())
    job = os.environ["SLURM_JOB_ID"]
    out = BASE / f"GPU_{job}"
    out.mkdir()
    rt = screen.restore(out / "runtime", screen.checked())
    point = plan["source_checkpoint"]
    assert load(point["receipt"], rt, read(plan["checkpoint_plan"]))["step"] == 10000
    assert rt.teacher is None and fingerprint(rt.model) == point["fingerprint"]
    project = torch.randn(2048,64,generator=torch.Generator().manual_seed(24601)).cuda()/8
    w, b = (plan["native_student_fixed_linear_map"][k] for k in ("weight","offset"))
    weight = torch.tensor(w,device="cuda",dtype=torch.float32)
    params = [p for p in rt.e.transformer.parameters() if p.requires_grad]
    dataset = Windows("train")
    evidence = []
    for row in plan["gradient_qualification_rows"]:
        w = row["window"]
        item = dataset.at(w)
        assert item["split"] == w["split"] == "train"
        seed = 246000 + 2000*w["episode_index"] + w["frame"]
        rt.model.eval()
        with torch.no_grad():
            h, meta = rt.action_conditioning_pass(item["current"], seed)
            assert not meta["GT_future_in_condition"] and meta["camera_order"] == ["external","wrist"]
            mem = rt.memories(h, item["current"])[0]
            assert_reader(rt, item, seed, mem)
            actual = grids(mem, project)[1].to(torch.float16)
            cached = torch.tensor(row["cached_native_grid"], device="cuda", dtype=torch.float16)
            assert torch.equal(actual, cached)
        del h, mem
        rt.train_mode()
        ordinary, mem = actor(rt, item, seed-100000)
        target = torch.tensor(row["frozen_teacher_map"], device="cuda", dtype=torch.float32)
        aux = training_target(mem, project, weight, b, target)
        g = torch.autograd.grad(ordinary, params, allow_unused=True, retain_graph=True)
        direct, *h = torch.autograd.grad(aux, [mem, *params], allow_unused=True)
        evidence.append(dict(window=w, exact_eval_cache=True,
                             wrist_tiles=permitted_support(direct,1,torch.arange(196,device="cuda")),
                             loss=float(aux.detach()), gradient=gradient_metrics(g,h)))
        print("WRIST_RESIDUAL_GRADIENT", evidence[-1], flush=True)
    assert fingerprint(rt.model) == point["fingerprint"]
    ratio = [r["gradient"]["depth_norm"]/r["gradient"]["native_norm"] for r in evidence]
    write(out / "completed.json", dict(utc=now(), job=job, node=node["NodeList"], plan=plan["identity_sha256"],
          unchanged_checkpoint=True, original_clean_only=True, new_policy_updates=0, new_rollouts=0,
          unweighted_gradient_ratio_median=float(np.median(ratio)), unweighted_gradient_ratio_p95=float(np.quantile(ratio,.95)),
          gradient_cosine_median=float(np.median([r["gradient"]["cosine"] for r in evidence])), rows=evidence))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("freeze","run"))
    freeze() if cli.parse_args().stage == "freeze" else run()
