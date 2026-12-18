"""Continue the native policy with the offline wrist target residual as auxiliary supervision."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from v33.common import SHARED, digest, now, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v182_joint_object_localization.probe import GRID, predict, ridge, weight_by_episode
from v227_clean_metric_geometry.depth import read
from v246_pregrasp_target_localization import measure, recover_and_compare
from . import qualify


BASE = qualify.BASE
OUT = BASE / "production"
PLAN = OUT / "plan.json"
ARM = "dinov2_wrist_target_residual"
ASSETS = SHARED / "assets/cosmos_visual_alignment" / BASE.name


def capacity():
    from v112_fresh_head_evaluation.budget import used_bytes
    from v154_wrist_metric_correspondence.storage import EVAL_BYTES, TRAIN_BYTES
    from v242_grip_surface_orientation import production as active

    state = active.capacity()
    remaining = sum(max(0, limit - used_bytes(active.ASSETS / name)) for name, limit in
                    (("training", TRAIN_BYTES), ("evaluation", EVAL_BYTES)))
    state["orientation_remaining_bytes"] = remaining
    state["projected_bytes"] += remaining
    state["admitted"] = state["admitted"] and state["projected_bytes"] <= state["limit"]
    return state


def checked():
    p = read(PLAN)
    assert p["identity_sha256"] == digest({k:v for k,v in p.items() if k != "identity_sha256"})
    assert p["original_clean_only"] and all(sha(path) == h for path,h in p["sources"].items())
    return p


def wrist_seed(w):
    return 246000 + 2000 * w["episode_index"] + w["frame"]


def freeze():
    from v111_scratch_multilayer_head.common import storage_snapshot_lock
    from v154_wrist_metric_correspondence.storage import EVAL_BYTES, TRAIN_BYTES
    from v229_wrist_depth_policy import prepare as matched

    assert not PLAN.exists()
    gpu = (BASE / "submission.txt").read_text().strip()
    slurm_done(gpu)
    evidence_path = BASE / f"GPU_{gpu}" / "completed.json"
    proof, qualification = read(evidence_path), read(qualify.PLAN)
    assert proof["unchanged_checkpoint"] and proof["original_clean_only"] and proof["plan"] == qualification["identity_sha256"]
    assert len(proof["rows"]) == 18 and all(r["exact_eval_cache"] and r["wrist_tiles"] == 196 and
                                           r["gradient"]["depth_norm"] > 0 for r in proof["rows"])
    release = BASE / "train_targets.json"
    raw = read(release)
    assert sha(release) == qualification["sources"][str(release)]
    assert raw["original_clean_only"] and raw["train_only"] and raw["fitted_without_target_episode"]
    training = [dict(window=r["window"], residual=r["residual"], pairs=list(range(196))) for r in raw["rows"]]
    assert len(training) == 321 and all(r["window"]["split"] == "train" for r in training)

    original = measure.checked()
    extraction_dir = recover_and_compare.BASE / f"comparison_GPU_{qualify.TEACHER_JOB}"
    receipt = read(extraction_dir / "completed.json")
    archive = {split:extraction_dir/f"{split}.npz" for split in measure.SPLITS}
    states, rows = {}, {}
    for split in measure.SPLITS:
        ids = [i for i, row in enumerate(original["rows"][split]) if "wrist_image" in row["views"]]
        rows[split] = [original["rows"][split][i] for i in ids]
        assert sha(archive[split]) == receipt["sources"][str(archive[split])]
        with np.load(archive[split], allow_pickle=False) as data:
            states[split] = data["states"][ids]
    train, held = (rows[s] for s in measure.SPLITS)
    episodes = np.array([r["window"]["episode_index"] for r in train])
    assert not set(episodes) & {r["window"]["episode_index"] for r in held}
    assert [r["window"] for r in train] == [r["window"] for r in training]
    target = np.array([r["views"]["wrist_image"]["target"]["center"] for r in train])
    soft = np.exp(-np.square(target[:,None] - GRID).sum(-1) / (2 * (.65 / 14)**2))
    prior = predict(states["validation"], ridge(states["train"], soft, weight_by_episode(episodes), .1))
    held_labels = [dict(window=r["window"], prior=row.tolist(), target=r["views"]["wrist_image"]["target"]["center"])
                   for r,row in zip(held,prior,strict=True)]

    old = matched.checked()
    assert old["checkpoint"] == qualification["source_checkpoint"]
    by_episode, by_task = defaultdict(list), defaultdict(list)
    for i, row in enumerate(training):
        by_episode[row["window"]["episode_index"]].append(i)
        by_task[row["window"]["task_index"]].append(i)
    for ep, ids in by_episode.items():
        ids.sort(key=lambda i:digest([248, ep, training[i]["window"]]))
    order = [ids[j] for j in range(max(map(len, by_episode.values()))) for ids in by_episode.values() if j < len(ids)]
    assert len(order) == len(set(order)) == len(training)
    schedule = [dict(r, wrist=order[(i//4)%len(order)] if (i+1)%4==0 else None) for i,r in enumerate(old["schedule"])]
    assert len(schedule) == 5000 and {r["wrist"] for r in schedule if r["wrist"] is not None} == set(order)
    calibration = [i for task, ids in sorted(by_task.items())
                   for i in sorted(ids, key=lambda i: digest([248, task, "calibration", i]))[:3]]
    assert len(calibration) == 27
    student = qualification["native_student_fixed_linear_map"]
    paths = (Path(__file__), Path(qualify.__file__), qualify.PLAN, evidence_path, release, matched.PLAN,
             measure.PLAN, *archive.values(), *(BASE / f for f in ("TRAIN_GPU.sbatch", "DEVELOPMENT_CPU.sbatch", "DEVELOPMENT_GPU.sbatch")))
    plan = {k:old[k] for k in ("checkpoint","anchor_plan","control","validation_indices","cases","protocol")}
    plan.update(utc=now(), arm=ARM, original_clean_only=True, training_labels=training, held_labels=held_labels,
                schedule=schedule, calibration=calibration, vision_weight=[*student["weight"],student["offset"]],
                sources={str(f):sha(f) for f in paths}, new_updates=5000, endpoint=15000,
                maximum_shared_reservation=TRAIN_BYTES + EVAL_BYTES,
                auxiliary_loss="MSE of fixed student wrist spatial residual map vs frozen DINOv2 out-of-episode map",
                expose_plus_to_training=False)
    with storage_snapshot_lock():
        state = capacity()
        forecast = state["projected_bytes"] + TRAIN_BYTES + EVAL_BYTES
        write(OUT / "capacity_at_admission.json", dict(utc=now(), baseline=state, projected_bytes=forecast))
        assert state["admitted"] and forecast <= state["limit"]
        plan["identity_sha256"] = digest(plan)
        write(PLAN,plan)
    print("WRIST_DINO_PRODUCTION_LOCKED", plan["identity_sha256"], len(training), len(held_labels), forecast, flush=True)


def inputs(label, device):
    import torch

    return torch.arange(196, device=device), None, torch.tensor(label["residual"],device=device,dtype=torch.float32)


def auxiliary(memory, project, view, tiles, ignored, weights, target):
    assert view == 1 and len(tiles) == 196 and ignored is None
    return qualify.training_target(memory,project,weights[:-1],weights[-1],target)


def validate(runtime, plan, out, number, project, weights):
    import torch
    from v6.data import Windows
    from v168_clean_object_motion_alignment.qualify import current
    from v218_proprio_memory_projection.screen import losses

    runtime.model.eval()
    held = Windows("validation")
    actions, by_episode, points = [], defaultdict(list), []
    with torch.no_grad():
        for index in plan["validation_indices"]:
            item = held.get(index)
            command = runtime.predict_action(item["current"],168000+index)
            mae, first = losses(runtime,command,item)
            actions.append(dict(key=item["key"],mae=mae,first_four=first))
        for label in plan["held_labels"]:
            w = label["window"]
            assert w["split"] == "validation"
            memory = current(runtime,held.at(w),wrist_seed(w))
            score = np.asarray(label["prior"]) + qualify.wrist_prediction(memory,project,weights[:-1],weights[-1]).cpu().numpy()
            error = float(256*np.linalg.norm(GRID[score.argmax()] - label["target"]))
            by_episode[w["episode_index"]].append(error)
            points.append(dict(window=w, error_px=error))
    path = out / f"validation_{number}.json"
    write(path,dict(action_windows=actions,action_mae=float(np.mean([r["mae"] for r in actions])),
                    first_four=float(np.mean([r["first_four"] for r in actions])),
                    wrist_localization_error_px=float(np.mean([np.mean(x) for x in by_episode.values()])),
                    wrist_localization=points))
    return path


def train():
    from v229_wrist_depth_policy import train as native

    with patch.multiple(native, OUT=OUT, checked=checked, inputs=inputs, auxiliary=auxiliary,
                        validate=validate, depth_seed=wrist_seed, SEED=24601):
        native.run()


def development(shard):
    from v237_grip_relative_surface import production as template

    keys = ("BASE", "OUT", "PLAN", "ARM", "ASSETS", "capacity", "checked")
    with patch.multiple(template, **{key:getattr(sys.modules[__name__],key) for key in keys}):
        template.development(shard)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("admit","train","development"))
    cli.add_argument("--shard",type=int,choices=range(7))
    p = cli.parse_args()
    if p.stage == "admit":
        from v237_grip_relative_surface import admit

        with patch.object(admit,"production",sys.modules[__name__]):
            admit.run()
    elif p.stage == "train":
        train()
    else:
        development(p.shard)
