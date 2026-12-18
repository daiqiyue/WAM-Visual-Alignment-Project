"""Measure whether the learned spatial signal transfers inside task neighborhoods."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import os
from pathlib import Path

import numpy as np

from v33.common import ROOT, allocation, digest, now, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v201_clean_foreground_support import masks
from v227_clean_metric_geometry.depth import read
from v331_current_spatial_edges import train
from v334_spatial_gradient_check.probe import statistics
from v335_spatial_video_gradient_cap import experiment as capped

from . import regions


BASE = Path(__file__).resolve().parent
PLAN = BASE / "plan.json"
COVERAGE = BASE / "coverage.npz"
STAGE = capped.BASE / "verified_stage_12500.json"
CAPPED = capped.BASE / "GPU_7233342_full"
SPLIT = ROOT / "dataset_split_v3.json"
VIEWS = ("image", "wrist_image")
STAGES = ("initial", "capped_2500")
TARGET = "task_neighborhood"
CONTROL = "displaced_neighborhood"


def load_masks():
    record = masks.BASE / "verified.json"
    proof = read(record)
    assert proof["plan"] == masks.checked()["identity_sha256"] and proof["original_clean_only"]
    assert not proof["policy_updates"] and not proof["new_policy_rollouts"]
    index = {r["episode_index"]: r for r in read(SPLIT)["episodes"]}
    coverage = {}
    sources = {str(record): sha(record), str(SPLIT): sha(SPLIT)}
    for path, checksum in proof["sources"].items():
        assert sha(path) == checksum
        group = read(path)
        data_path = group["coverage"]
        assert sha(data_path) == group["coverage_sha256"] and group["plan"] == proof["plan"]
        sources.update({path: checksum, data_path: group["coverage_sha256"]})
        with np.load(data_path, allow_pickle=False) as source:
            grid = source["coverage"]
        assert grid.shape == (len(group["rows"]), 196) and grid.dtype == np.uint16
        for row, values in zip(group["rows"], grid, strict=True):
            episode = index[row["episode"]]
            assert episode["split"] == row["split"] and episode["task_index"] == group["task"]
            if row["split"] not in ("train", "validation"):
                continue
            frame = row["frame"]
            assert 0 <= frame < episode["length"]
            pair = coverage.setdefault((row["episode"], frame), np.zeros((2, 196), dtype=np.uint16))
            camera = VIEWS.index(row["camera"])
            np.maximum(pair[camera], values, out=pair[camera])
    return index, coverage, sources


def freeze():
    assert not PLAN.exists() and not COVERAGE.exists()
    common = train.checked()
    audited = read(STAGE)
    receipt_path = CAPPED / "checkpoint_12500_receipt.json"
    receipt = read(receipt_path)
    assert audited["job"] == "7233342" and audited["confirmed_updates"] == 2500
    assert audited["checkpoint"] == receipt["sha256"] == sha(receipt["path"])
    assert all(sha(f) == h for f, h in audited["evidence"].items())
    index, mask_table, sources = load_masks()
    buckets = defaultdict(list)
    for (episode_id, frame), coverage in mask_table.items():
        episode = index[episode_id]
        if frame + 25 >= episode["length"] or not coverage.any(axis=1).all():
            continue
        coverage = coverage.reshape(2, 14, 14)
        mass, overlap = regions.support(regions.weights(coverage))
        if not (mass > 0).all() or not (overlap <= .25).all():
            continue
        task = episode["task_index"]
        phase = 3 * frame // episode["length"]
        window = dict(episode_index=episode_id, frame=frame, task_index=task, split=episode["split"])
        buckets[(window["split"], task, phase)].append((dict(window=window,
            phase=phase, edge_mass=mass.tolist(), overlap=overlap.tolist()), coverage))
    selected, coverage = [], []
    for key in sorted(buckets):
        seen = set()
        quota = 1 if key[0] == "train" else 3
        ordered = sorted(buckets[key], key=lambda pair: digest(["original_clean_region", pair[0]["window"]]))
        for row, values in ordered:
            episode = row["window"]["episode_index"]
            if episode in seen:
                continue
            selected.append(row)
            coverage.append(values)
            seen.add(episode)
            if len(seen) == quota:
                break
    split_sizes = Counter(r["window"]["split"] for r in selected)
    by_split = {s: {r["window"]["task_index"] for r in selected if r["window"]["split"] == s} for s in split_sizes}
    assert set(split_sizes) == {"train", "validation"} and all(v == set(range(10)) for v in by_split.values())
    assert split_sizes["train"] >= 20 and split_sizes["validation"] >= 40
    train_ids = {r["window"]["episode_index"] for r in selected if r["window"]["split"] == "train"}
    held_ids = {r["window"]["episode_index"] for r in selected if r["window"]["split"] == "validation"}
    assert not train_ids & held_ids
    np.savez_compressed(COVERAGE, coverage=np.stack(coverage))
    inputs = (Path(__file__), Path(regions.__file__), BASE / "GPU.sbatch", BASE / "CPU.sbatch",
              COVERAGE, train.PLAN, capped.PLAN, STAGE, receipt_path, CAPPED / "weight.json")
    sources.update({str(f): sha(f) for f in inputs})
    plan = dict(utc=now(), locked_clean_windows=selected, clean_only=True, no_optimizer_steps=True,
                unique_episodes={"train": len(train_ids), "validation": len(held_ids)},
                counts=dict(split_sizes), cap_receipt=receipt,
                start_checkpoint=common["checkpoint"], cap_weight=read(CAPPED / "weight.json")["weight"],
                max_weight_overlap=.25, source_sha256=sources)
    plan["identity_sha256"] = digest(plan)
    write(PLAN, plan)
    print("EXACT_MASKED_CLEAN_WINDOWS", dict(split_sizes), plan["unique_episodes"], flush=True)


def checked():
    p = read(PLAN)
    assert p["identity_sha256"] == digest({k: v for k, v in p.items() if k != "identity_sha256"})
    assert p["no_optimizer_steps"] and p["clean_only"]
    assert all(sha(f) == h for f, h in p["source_sha256"].items())
    return p


def run():
    import torch
    from v6.data import Windows
    from v67_arps.utils import fingerprint
    from v92_checkpoint_io.checkpoint import load
    from v124_future_noise_medoid import screen
    from v168_clean_object_motion_alignment.qualify import optimizer

    node = allocation()
    assert "H100" in torch.cuda.get_device_name().upper()
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    p = checked()
    common = train.checked()
    out = BASE / f"GPU_{os.environ['SLURM_JOB_ID']}"
    out.mkdir()
    runtime = screen.restore(out / "runtime", screen.checked())
    opt = optimizer(runtime)
    teacher = train.teacher_model()
    dataset = {key: Windows(key) for key in p["counts"]}
    video_params = [param for param in runtime.e.transformer.parameters() if param.requires_grad]
    with np.load(COVERAGE, allow_pickle=False) as saved:
        coverage = saved["coverage"]
    outcomes = {}
    for stage, step, receipt, plan in (
        (STAGES[0], 10000, p["start_checkpoint"]["receipt"], read(common["anchor_plan"])),
        (STAGES[1], 12500, p["cap_receipt"], read(capped.PLAN)),
    ):
        assert load(receipt, runtime, plan, opt)["step"] == step
        fixed = fingerprint(runtime.model)
        if stage == STAGES[0]:
            assert fixed == p["start_checkpoint"]["fingerprint"]
        variance = tuple(opt.state[param]["exp_avg_sq"] for param in video_params)
        rows = []
        for i, (spec, patch_coverage) in enumerate(zip(p["locked_clean_windows"], coverage, strict=True)):
            w = spec["window"]
            item = dataset[w["split"]].at(w)
            assert item["split"] == w["split"] and item["key"] == f"episode{w['episode_index']}:frame{w['frame']}"
            current = item["current"]
            target = teacher(current)
            weights = regions.weights(patch_coverage)
            seed = 168000 + i
            gradients = None
            if w["split"] == "train":
                runtime.train_mode()
                action, memory = train.actor_memory(runtime, item, i)
                measured = regions.losses(memory, target, weights)
                a = torch.autograd.grad(action, video_params, retain_graph=True, allow_unused=True)
                gradients = [torch.autograd.grad(loss.mean(), video_params, retain_graph=j == 0, allow_unused=True)
                             for j, loss in enumerate(measured)]
                assert bool(item["future_valid"].all())
                v = runtime.video_training_pass(current, item["future_rgb"], 110000 + i)
                vg = torch.autograd.grad(v, video_params, allow_unused=True)
                gradients = {name: statistics(a, vg, g, variance, p["cap_weight"])
                             for name, g in zip((TARGET, CONTROL), gradients, strict=True)}
            else:
                runtime.model.eval()
                with torch.no_grad():
                    f, meta = runtime.action_conditioning_pass(current, seed)
                    assert not meta["GT_future_in_condition"] and meta["camera_order"] == ["external", "wrist"]
                    measured = regions.losses(runtime.memories(f, current), target, weights)
            rows.append(dict(window=w, key=item["key"], gradient=gradients,
                             spatial={name: x.detach().cpu().tolist() for name, x in zip((TARGET, CONTROL), measured, strict=True)}))
            if (i + 1) % 15 == 0:
                print("MASKED_REAL_CLEAN_WINDOWS", stage, i + 1, flush=True)
        assert fixed == fingerprint(runtime.model) and all(w.grad is None for w in runtime.model.parameters())
        outcomes[stage] = rows
    write(out / "completed.json", dict(utc=now(), node=node["NodeList"], plan=p["identity_sha256"], stages=outcomes,
                                       new_optimiser_updates=0, new_rollouts=0, plus_input=False))


def audit(job):
    slurm_done(job)
    plan = checked()
    source = BASE / f"GPU_{job}/completed.json"
    record = read(source)
    assert record["plan"] == plan["identity_sha256"] and not record["plus_input"]
    assert record["new_optimiser_updates"] == record["new_rollouts"] == 0
    initial, end = [record["stages"][s] for s in STAGES]
    assert [r["window"] for r in initial] == [r["window"] for r in end] == [r["window"] for r in plan["locked_clean_windows"]]
    by_episode = defaultdict(list)
    for a, b in zip(initial, end, strict=True):
        assert a["key"] == b["key"]
        if a["window"]["split"] == "validation":
            by_episode[a["window"]["episode_index"]].append([[row["spatial"][m] for m in (TARGET, CONTROL)] for row in (a, b)])
    means = np.stack([np.mean(values, axis=0) for values in by_episode.values()])
    assert len(means) == plan["unique_episodes"]["validation"] and np.isfinite(means).all()
    delta = means[:, 1] - means[:, 0]
    excess = delta[:, 0] - delta[:, 1]
    indices = np.random.default_rng(346).integers(len(means), size=(10000, len(means)))
    held = dict(episode_count=len(by_episode), order=[TARGET, CONTROL], view_order=list(VIEWS),
                initial=means[:, 0].mean(0).tolist(), capped_2500=means[:, 1].mean(0).tolist(),
                target_minus_displaced_improvement_definition="target change minus displaced change",
                target_minus_displaced_change=excess.mean(0).tolist(),
                paired_episode_delta95=np.quantile(excess[indices].mean(1), [.025, .975], axis=0).T.tolist())
    training = {}
    for stage, rows in zip(STAGES, (initial, end), strict=True):
        gradients = [r["gradient"] for r in rows if r["window"]["split"] == "train"]
        assert len(gradients) == plan["counts"]["train"] and all(g is not None for g in gradients)
        training[stage] = {name: dict(weighted_aux_vs_ordinary_median=float(np.median([
                row[name]["weighted_to_action_video"] for row in gradients])),
            conflicts_with_frozen_adam_action_direction=sum(row[name]["weighted_projected_aux"] < 0 for row in gradients))
            for name in (TARGET, CONTROL)}
    dest = BASE / "verified.json"
    assert not dest.exists()
    write(dest, dict(utc=now(), job=job, plan=plan["identity_sha256"], source_sha256=sha(source),
                    original_clean_only=True, new_optimiser_updates=0, new_rollouts=0, held=held, gradient=training))
    print(held, training, flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", "run", "audit"))
    cli.add_argument("job", nargs="?")
    args = cli.parse_args()
    if args.stage == "audit":
        audit(args.job)
    else:
        {"freeze": freeze, "run": run}[args.stage]()
