"""Train and directly evaluate clean wrist surface-normal alignment."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from v33.common import SHARED, digest, now, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v227_clean_metric_geometry.depth import read
from v237_grip_relative_surface import prepare as source_labels
from v237_grip_relative_surface.production import inputs
from v242_grip_surface_orientation import full, gradient, screen


BASE = screen.BASE
OUT = BASE / "production"
PLAN = OUT / "plan.json"
ARM = "wrist_grip_surface_orientation"
ASSETS = SHARED / "assets/cosmos_visual_alignment" / BASE.name


def capacity():
    from v238_gripper_filter_direct.evaluate import capacity as prior_capacity

    prior = prior_capacity()
    return dict(**{k: v for k,v in prior["prior"].items() if k not in ("projected_bytes", "admitted")},
                projected_bytes=prior["forecast"], admitted=prior["admitted"],
                gripper_filter_remaining_bytes=prior["new_evaluation_reserve"],
                grip_surface_remaining_bytes=prior["grip_remaining_bytes"])


def checked():
    plan = read(PLAN)
    assert plan["identity_sha256"] == digest({k: v for k,v in plan.items() if k != "identity_sha256"})
    assert plan["original_clean_only"] and all(sha(p) == h for p,h in plan["sources"].items())
    return plan


def labels(split, path, receipt, label_sources):
    assert sha(path) == receipt["sources"][str(path)]
    with np.load(path, allow_pickle=False) as data:
        archive = {k: data[k] for k in data.files}
    frozen = read(source_labels.PLAN)
    flattened = [(r["window"], t) for r in frozen["rows"][split] for t in r["tiles"]]
    indexed = screen.build(flattened, archive)
    windows = {}
    for (episode, frame, tile), (index, _) in indexed.items():
        raw = label_sources.get((episode, frame, tile))
        if raw is None:
            continue
        window = flattened[index][0]
        assert raw["split"] == window["split"] == split and raw["task"] == window["task_index"]
        result = windows.setdefault((episode, frame), dict(window=window, pairs=[]))
        result["pairs"].append(dict(tile=tile, correction_input=archive["geometry"][index].tolist(),
                                    target=raw["tool_normal"]))
    return list(windows.values())


def freeze():
    from v111_scratch_multilayer_head.common import storage_snapshot_lock
    from v112_fresh_head_evaluation.budget import used_bytes
    from v154_wrist_metric_correspondence.storage import EVAL_BYTES, TRAIN_BYTES
    from v229_wrist_depth_policy import prepare as native

    OUT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    selection = read(gradient.PLAN)
    job = (gradient.BASE/"submission.txt").read_text().strip()
    slurm_done(job)
    gradient_path = gradient.BASE/f"GPU_{job}/completed.json"
    evidence = read(gradient_path)
    assert evidence["plan"] == selection["identity_sha256"] and evidence["exact_model_fingerprint"]
    assert evidence["original_clean_only"] and evidence["policy_updates"] == evidence["new_scored_rollouts"] == 0
    assert [r["window"] for r in evidence["rows"]] == [r["window"] for r in selection["rows"]]
    assert len(evidence["rows"]) == 20 and len({r["window"]["task_index"] for r in evidence["rows"]}) == 10
    assert all(1 <= r["direct_wrist_tiles"] <= r["target_tiles"] and r["gradient"]["depth_norm"] > 0
               for r in evidence["rows"])
    proof_path = full.BASE/"verified.json"
    proof = read(proof_path)
    assert proof["supported"] and proof["only_original_clean"]
    label_sources = {}
    for path,h in proof["sources"].items():
        assert sha(path) == h
        for row in read(path)["rows"]:
            if row["rejection"] is None:
                key = row["episode"], row["frame"], row["tile"]
                assert key not in label_sources
                label_sources[key] = row
    source = source_labels.BASE/"verified_readout.json"
    receipt = read(source)
    paths = [Path(path) for path in receipt["sources"] if Path(path).suffix == ".npz"]
    files = {path.stem: path for path in paths}
    training, held = (labels(split, files[split], receipt, label_sources) for split in ("train", "validation"))
    assert not ({r["window"]["episode_index"] for r in training} & {r["window"]["episode_index"] for r in held})
    for split, rows in zip(("train", "validation"), (training, held), strict=True):
        assert len({r["window"]["episode_index"] for r in rows}) == proof["coverage"][split]["episodes"]
        assert sum(len(r["pairs"]) for r in rows) == proof["coverage"][split]["tiles"]
    matched = native.checked()
    assert matched["checkpoint"]["receipt"]["sha256"] == selection["point"]
    by_episode, by_task = defaultdict(list), defaultdict(list)
    for i, row in enumerate(training):
        by_episode[row["window"]["episode_index"]].append(i)
        by_task[row["window"]["task_index"]].append(i)
    for ep, rows in by_episode.items():
        rows.sort(key=lambda i: digest([242, ep, training[i]["window"]["frame"]]))
    order = [seq[j] for j in range(max(map(len, by_episode.values()))) for seq in by_episode.values() if j < len(seq)]
    assert len(order) == len(set(order)) == len(training)
    schedule = [dict(row, wrist=order[(i//4) % len(order)] if (i+1) % 4 == 0 else None)
                for i,row in enumerate(matched["schedule"])]
    assert len(schedule) == 5000 and {r["wrist"] for r in schedule if r["wrist"] is not None} == set(order)
    calibrate = [i for _, options in sorted(by_task.items())
                 for i in sorted(options, key=lambda j: digest([242,"production_calibration",j]))[:3]]
    assert len(calibrate) == 30
    sources = (Path(__file__), BASE/"admit.py", BASE/"TRAIN_GPU.sbatch", BASE/"DEVELOPMENT_CPU.sbatch",
               BASE/"DEVELOPMENT_GPU.sbatch", gradient_path, gradient.PLAN, proof_path, source, native.PLAN, *paths)
    plan = {k: matched[k] for k in ("checkpoint", "anchor_plan", "control", "validation_indices", "cases", "protocol")}
    plan.update(utc=now(), arm=ARM, original_clean_only=True, training_labels=training, held_labels=held, schedule=schedule,
                calibration=calibrate, vision_weight=selection["readout"], sources={str(p):sha(p) for p in sources},
                expected_anchor_angle=proof["metrics"]["angular_deg"]["correct_visual"],
                new_updates=5000, endpoint=15000, maximum_shared_reservation=TRAIN_BYTES+EVAL_BYTES)
    with storage_snapshot_lock():
        room = capacity()
        own = sum(max(0, limit - used_bytes(ASSETS/name)) for name,limit in (("training",TRAIN_BYTES),("evaluation",EVAL_BYTES)))
        forecast = room["projected_bytes"]+own
        write(OUT/"capacity_at_admission.json", dict(utc=now(), baseline=room, own_pending_bytes=own, projected_bytes=forecast))
        assert room["admitted"] and forecast <= room["limit"]
        plan["identity_sha256"] = digest(plan)
        write(PLAN, plan)
    print("SURFACE_NORMAL_FULL_TRAIN_LOCKED", plan["identity_sha256"], len(training), len(held), forecast, flush=True)


def auxiliary(memory, project, view, tiles, geometry, weights, targets):
    assert view == 1
    return gradient.penalty(memory, project, tiles[:, 0], geometry, weights, targets)


def validate(runtime, plan, out, number, project, weights):
    import torch
    import torch.nn.functional as F
    from v6.data import Windows
    from v218_proprio_memory_projection.screen import losses
    from v228_action_metric_depth.qualify import features
    from v229_wrist_depth_policy import train as native

    runtime.model.eval()
    held = Windows("validation")
    rows, geometry, episodes = [], [], defaultdict(list)
    with torch.no_grad():
        for index in plan["validation_indices"]:
            item = held.get(index)
            control = runtime.predict_action(item["current"], 168000+index)
            mae, first = losses(runtime, control, item)
            rows.append(dict(key=item["key"], mae=mae, first_four=first))
        for sample in plan["held_labels"]:
            w = sample["window"]
            memory = native.current(runtime, held.at(w), native.depth_seed(w))
            tiles, position, truth = inputs(sample, memory.device)
            visual = features(memory, project)[1, tiles[:, 0]]
            direction = F.normalize(torch.cat((position,visual),dim=1) @ weights,dim=-1,eps=1e-6)
            error = torch.rad2deg(torch.acos((direction*truth).sum(-1).clamp(-1,1))).cpu().tolist()
            episodes[w["episode_index"]].extend(error)
            geometry.append(dict(window=w, angular_error_degrees=error))
    angle = float(np.mean([np.mean(values) for values in episodes.values()]))
    if number == 10000:
        assert abs(angle - plan["expected_anchor_angle"]) <= .03, (angle, plan["expected_anchor_angle"])
    path = out/f"validation_{number}.json"
    write(path, dict(action_windows=rows, action_mae=float(np.mean([r["mae"] for r in rows])),
                     first_four=float(np.mean([r["first_four"] for r in rows])),
                     orientation_degrees=angle, surface_orientation=geometry))
    return path


def train():
    from v229_wrist_depth_policy import train as native

    with patch.multiple(native, OUT=OUT,checked=checked,inputs=inputs,auxiliary=auxiliary,validate=validate):
        native.run()


def development(shard):
    from v237_grip_relative_surface import production as template

    this = sys.modules[__name__]
    fields = ("BASE", "OUT", "PLAN", "ARM", "ASSETS", "capacity", "checked")
    # The direct evaluator already verifies the frozen checkpoint, seeds, and compact video quota.
    with patch.multiple(template, **{key:getattr(this,key) for key in fields}):
        template.development(shard)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("train", "development"))
    cli.add_argument("--shard", type=int, choices=range(7))
    args = cli.parse_args()
    development(args.shard) if args.stage == "development" else train()
