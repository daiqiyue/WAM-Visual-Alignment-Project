"""Verify live gradients from clean surface orientation to the native video adapter."""

from collections import defaultdict
import os
from pathlib import Path
import sys

import numpy as np

from v33.common import allocation, digest, now, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v227_clean_metric_geometry.depth import read
from v227_clean_metric_geometry.recovery.depth_readout import coefficient
from v237_grip_relative_surface import prepare as parent
from v242_grip_surface_orientation import full, screen


BASE = screen.BASE / "gradient"
PLAN = BASE / "plan.json"


def penalty(memory, projection, tiles, geometry, weight, target):
    import torch.nn.functional as F
    from v228_action_metric_depth.qualify import features

    visual = features(memory, projection)[1, tiles]
    joint = (geometry @ weight[:geometry.shape[1]]) + (visual @ weight[geometry.shape[1]:])
    return (1 - (F.normalize(joint.float(), dim=-1, eps=1e-6) * target).sum(-1)).mean()


def test_cpu():
    import torch
    from v228_action_metric_depth.qualify import permitted_support

    rng = torch.Generator().manual_seed(242)
    memory = torch.randn(1,784,2048,generator=rng,requires_grad=True)
    projection = torch.randn(2048,8,generator=rng)
    weights = torch.randn(10,3,generator=rng)
    tiles = torch.tensor([21, 38, 149])
    truth = torch.nn.functional.normalize(torch.randn(3,3,generator=rng),dim=-1)
    objective = penalty(memory, projection, tiles, torch.ones(3,2), weights, truth)
    direct, = torch.autograd.grad(objective, memory)
    assert permitted_support(direct, 1, tiles) == len(tiles)


def freeze():
    BASE.mkdir(exist_ok=True)
    assert not PLAN.exists()
    test_cpu()
    audit_job = dict(line.split("=") for line in (full.BASE/"submission.txt").read_text().splitlines())["audit"]
    slurm_done(audit_job)
    evidence_path = full.BASE/"verified.json"
    evidence = read(evidence_path)
    assert evidence["supported"] and evidence["only_original_clean"]
    assert evidence["policy_updates"] == evidence["scored_rollouts"] == evidence["shared_writes"] == 0
    fits = {}
    for path,h in evidence["sources"].items():
        assert sha(path) == h
        for item in read(path)["rows"]:
            if item["split"] == "train" and item["rejection"] is None:
                key = item["episode"], item["frame"], item["tile"]
                assert key not in fits
                fits[key] = np.asarray(item["tool_normal"])
    actor = read(parent.PLAN)
    source = parent.BASE/"verified_readout.json"
    archive = read(source)
    train_path, = (Path(path) for path in archive["sources"] if Path(path).name == "train.npz")
    assert sha(train_path) == archive["sources"][str(train_path)]
    with np.load(train_path, allow_pickle=False) as data:
        raw = {k: data[k] for k in data.files}
    rows = [(sample["window"], point) for sample in actor["rows"]["train"] for point in sample["tiles"]]
    want = screen.build(rows, raw)
    assert fits.keys() <= want.keys() and len(fits) == evidence["coverage"]["train"]["tiles"]
    design = screen.data_subset(raw, {want[key][0]: normal for key,normal in fits.items()})
    _, inverse, count = np.unique(design["episodes"], return_inverse=True, return_counts=True)
    matrix = screen.designs(design)["correct_visual"]
    weights = np.stack([coefficient(matrix, normal, 1/count[inverse]) for normal in design["normal"].T], axis=1)
    windows = defaultdict(list)
    for key,normal in fits.items():
        ep, frame, tile = key
        index, xyz = want[key]
        windows[ep,frame].append(dict(tile=tile, geometry=raw["geometry"][index].tolist(),
                                      normal=normal.tolist(), distance=float(np.linalg.norm(xyz))))
    selected = []
    for task in range(10):
        options = [sample["window"] for sample in actor["rows"]["train"] if sample["window"]["task_index"] == task
                   and (sample["window"]["episode_index"],sample["window"]["frame"]) in windows]
        lookup = lambda w: windows[w["episode_index"],w["frame"]]
        near_pick = min(options, key=lambda w: (
            not any(r["distance"] <= .12 for r in lookup(w)), digest([242,"gradient_near",w])))
        other_pick = min((w for w in options if w["episode_index"] != near_pick["episode_index"]),
                         key=lambda w: digest([242,"gradient_other",w]))
        selected.extend(dict(window=w, targets=sorted(lookup(w),key=lambda r:r["tile"])) for w in (near_pick,other_pick))
    paths = (Path(__file__), screen.BASE/"GRADIENT_GPU.sbatch", source, train_path, parent.PLAN, evidence_path)
    plan = dict(utc=now(), original_clean_only=True, readout=weights.tolist(), rows=selected,
                point=actor["point"], sources={str(p):sha(p) for p in paths})
    plan["identity_sha256"] = digest(plan)
    write(PLAN, plan)
    print("locked real gradient plan", plan["identity_sha256"], len(selected), flush=True)


def run():
    import torch
    from v6.data import Windows
    from v67_arps.utils import fingerprint
    from v92_checkpoint_io.checkpoint import load
    from v124_future_noise_medoid import screen as restored
    from v159_carried_region_alignment.qualify import actor
    from v204_local_foreground_alignment.data import DIM, SEED
    from v217_visual_proprio_reliability import probe as anchor
    from v228_action_metric_depth.qualify import gradient_metrics, permitted_support

    node = allocation()
    assert "H100" in torch.cuda.get_device_name().upper()
    plan = read(PLAN)
    assert plan["identity_sha256"] == digest({k:v for k,v in plan.items() if k != "identity_sha256"})
    assert plan["original_clean_only"] and all(sha(p) == h for p,h in plan["sources"].items())
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    job = os.environ["SLURM_JOB_ID"]
    out = BASE/f"GPU_{job}"
    out.mkdir(exist_ok=False)
    runtime = restored.restore(out/"runtime", restored.checked())
    old = anchor.checked()
    point = old["checkpoint"]
    assert point["receipt"]["sha256"] == plan["point"]
    assert load(point["receipt"], runtime, read(old["anchor_plan"]))["step"] == 10000
    assert runtime.teacher is None and fingerprint(runtime.model) == point["fingerprint"]
    proj = torch.randn((2048,DIM), generator=torch.Generator().manual_seed(SEED)).cuda() / DIM**.5
    weight = torch.tensor(plan["readout"], device=proj.device, dtype=torch.float32)
    params = [p for p in runtime.e.transformer.parameters() if p.requires_grad]
    dataset = Windows("train")
    runtime.train_mode()
    rows = []
    for index, sample in enumerate(plan["rows"]):
        item = dataset.at(sample["window"])
        assert item["split"] == sample["window"]["split"] == "train"
        action, memory = actor(runtime, item, 242000+index)
        targets = sample["targets"]
        tiles = torch.tensor([r["tile"] for r in targets], device=memory.device)
        geom = torch.tensor([r["geometry"] for r in targets], device=memory.device, dtype=torch.float32)
        normal = torch.tensor([r["normal"] for r in targets], device=memory.device, dtype=torch.float32)
        loss = penalty(memory, proj, tiles, geom, weight, normal)
        g = torch.autograd.grad(action, params, allow_unused=True, retain_graph=True)
        direct, *h = torch.autograd.grad(loss, [memory,*params], allow_unused=True)
        row = dict(window=sample["window"], direct_wrist_tiles=permitted_support(direct,1,tiles),
                   target_tiles=len(targets), gradient=gradient_metrics(g,h), orientation_loss=float(loss.detach()))
        rows.append(row)
        print("CLEAN_NORMAL_GRADIENT", row, flush=True)
    assert fingerprint(runtime.model) == point["fingerprint"]
    ratios = [r["gradient"]["depth_norm"]/r["gradient"]["native_norm"] for r in rows]
    write(out/"completed.json", dict(utc=now(), job=job, node=node["NodeList"], plan=plan["identity_sha256"],
          original_clean_only=True, exact_model_fingerprint=True, rows=rows,
          unweighted_to_action_gradient_median=float(np.median(ratios)),
          unweighted_to_action_gradient_p95=float(np.quantile(ratios,.95)),
          policy_updates=0, new_scored_rollouts=0, shared_writes=0))


if __name__ == "__main__":
    freeze() if sys.argv[1:] == ["--freeze"] else run()
