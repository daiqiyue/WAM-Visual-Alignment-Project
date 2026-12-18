"""Train and directly evaluate the tool-relative surface loss on the native policy."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

import numpy as np

from v33.common import ROOT, SHARED, digest, now, sha, write
from v227_clean_metric_geometry.depth import read
from . import prepare


BASE = prepare.BASE
OUT = BASE / "production"
PLAN = OUT / "plan.json"
ARM = "wrist_grip_relative_surface"
ASSETS = SHARED / "assets/cosmos_visual_alignment" / BASE.name


def capacity():
    from v112_fresh_head_evaluation.budget import used_bytes
    from v154_wrist_metric_correspondence.storage import EVAL_BYTES, TRAIN_BYTES
    from v232_direct_recovery.entry import capacity as previous_capacity

    report = previous_capacity("depth")  # Already reserves the height branch.
    previous = ASSETS.parent / "v229_wrist_depth_policy"
    extra = sum(max(0, budget - used_bytes(previous / part)) for part, budget in
                (("training", TRAIN_BYTES), ("evaluation", EVAL_BYTES)))
    report["other_native_branch_remaining_capacity"][previous.name] = extra
    report["projected_bytes"] += extra
    report["admitted"] = report["admitted"] and report["projected_bytes"] <= report["limit"]
    return report


def labels(plan, part, weights, source):
    with np.load(source, allow_pickle=False) as archived:
        geometry = np.asarray(archived["geometry"])
        origin = np.asarray(archived["offset"])
        assert len(geometry) == len(origin) == plan["coverage"][part]["tiles"]
        baseline = geometry @ weights[:geometry.shape[1]]
        assert np.isfinite(baseline).all() and len(weights[geometry.shape[1]:]) == 64
    pos, rows = 0, []
    for rec in plan["rows"][part]:
        group = []
        for tile in rec["tiles"]:
            group.append(dict(tile=tile["tile"], target=tile["target"],
                              correction_input=[*origin[pos], *tile["ray"], float(baseline[pos])]))
            pos += 1
        rows.append(dict(window=rec["window"], pairs=group))
    assert pos == len(geometry)
    return rows


def checked():
    p = read(PLAN)
    assert p["identity_sha256"] == digest({k: v for k,v in p.items() if k != "identity_sha256"})
    assert p["original_clean_only"] and all(sha(path) == value for path,value in p["sources"].items())
    return p


def freeze():
    from v154_wrist_metric_correspondence.storage import EVAL_BYTES, TRAIN_BYTES
    from v166_clean_object_motion_readout.probe import slurm_done
    from v229_wrist_depth_policy import prepare as previous

    OUT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    launch = BASE / "readout_submission.json"
    dispatch = read(launch)
    slurm_done(dispatch["job"])
    slurm_done(dispatch["audit"])
    verdict = BASE / "verified_readout.json"
    evidence = read(verdict)
    assert evidence["job"] == dispatch["job"] and evidence["original_clean_only"]
    assert evidence["candidate_improves_over_both"] and evidence["contributions_confirmed_tasks"] == 10
    assert all(r["episode_95_m"][1] < 0 for r in evidence["metrics"]["near_gripper"]["paired_vs"].values())
    assert all(sha(p) == h for p,h in evidence["sources"].items())
    ready = read(prepare.PLAN)
    assert ready["identity_sha256"] == dispatch["label_plan"]
    run = BASE / f"GPU_{dispatch['job']}"
    proof = run / "completed.json"
    coef = np.asarray(read(proof)["readout"])
    train, held = [labels(ready, part, coef, run / f"{part}.npz") for part in prepare.SPLITS]
    prior = previous.checked()
    assert prior["checkpoint"]["receipt"]["sha256"] == ready["point"]
    episodes = defaultdict(list)
    for i, row in enumerate(train):
        episodes[row["window"]["episode_index"]].append(i)
    for key, indices in episodes.items():
        indices.sort(key=lambda i: digest([237, key, train[i]["window"]["frame"]]))
    sequence = [indices[k] for k in range(max(map(len, episodes.values()))) for indices in episodes.values() if k < len(indices)]
    assert len(sequence) == len(set(sequence)) == len(train)
    schedule = [dict(s, wrist=sequence[(i//4) % len(sequence)] if (i+1) % 4 == 0 else None)
                for i,s in enumerate(prior["schedule"])]
    assert len(schedule) == 5000 and {s["wrist"] for s in schedule if s["wrist"] is not None} == set(range(len(train)))
    by_task = defaultdict(list)
    for i, row in enumerate(train):
        by_task[row["window"]["task_index"]].append(i)
    cal = [i for _,items in sorted(by_task.items()) for i in sorted(items,key=lambda n: digest([237,"calibrate",n]))[:3]]
    room = capacity()
    room["projected_with_new_geometry"] = room["projected_bytes"] + TRAIN_BYTES + EVAL_BYTES
    write(OUT / "capacity_at_admission.json", room)
    assert room["admitted"] and room["projected_with_new_geometry"] <= room["limit"]
    plan = {k: prior[k] for k in ("checkpoint", "anchor_plan", "control", "validation_indices", "cases", "protocol")}
    paths = (Path(__file__), BASE / "admit.py", BASE / "ADMIT_CPU.sbatch", BASE / "TRAIN_GPU.sbatch", BASE / "DEVELOPMENT_CPU.sbatch", BASE / "DEVELOPMENT_GPU.sbatch",
             launch, verdict, proof, prepare.PLAN, previous.PLAN)
    plan.update(utc=now(), arm=ARM, original_clean_only=True, training_labels=train, held_labels=held, schedule=schedule,
                calibration=cal, vision_weight=coef[-64:].tolist(), sources={str(p): sha(p) for p in paths},
                new_updates=5000, endpoint=15000, maximum_shared_reservation=TRAIN_BYTES+EVAL_BYTES)
    plan["identity_sha256"] = digest(plan)
    write(PLAN, plan)
    print("GRIP_SURFACE_FULL_TRAIN_LOCKED",plan["identity_sha256"],len(train),len(held),len(cal),room["projected_with_new_geometry"],flush=True)


def inputs(label, device):
    import torch

    tiles = torch.tensor([r["tile"] for r in label["pairs"]], device=device, dtype=torch.long)
    def values(field):
        return torch.tensor([r[field] for r in label["pairs"]], device=device, dtype=torch.float32)
    # The common support check reads both columns; there is one supervised site per row here.
    return torch.stack((tiles, tiles), dim=-1), values("correction_input"), values("target")


def predict(memory, project, view, tiles, geometry, weights):
    from v228_action_metric_depth.qualify import features

    visual = features(memory, project)[view, tiles[:, 0]]
    camera_z = geometry[:, 6] + visual @ weights
    return geometry[:, :3] + camera_z[:, None] * geometry[:, 3:6]


def auxiliary(memory, project, view, tiles, geometry, weights, targets):
    import torch.nn.functional as F

    return F.smooth_l1_loss(predict(memory, project, view, tiles, geometry, weights), targets, beta=.015)


def validate(runtime, plan, out, number, projection, weights):
    import torch
    from v6.data import Windows
    from v218_proprio_memory_projection.screen import losses
    from v229_wrist_depth_policy import train as native
    from .readout import CAMERA_Z_LIMITS

    runtime.model.eval()
    held = Windows("validation")
    rows, geometry, episodes = [], [], defaultdict(list)
    with torch.no_grad():
        for index in plan["validation_indices"]:
            item = held.get(index)
            control = runtime.predict_action(item["current"], 168000 + index)
            mae, first = losses(runtime, control, item)
            rows.append(dict(key=item["key"], mae=mae, first_four=first))
        for sample in plan["held_labels"]:
            w = sample["window"]
            item = held.at(w)
            memory = native.current(runtime, item, native.depth_seed(w))
            tiles, g, target = inputs(sample, memory.device)
            predicted = predict(memory, projection, 1, tiles, g, weights)
            # Clamp with the same physical range as frozen evaluation rather than angular coordinates.
            ray = g[:, 3:6]
            measured_depth = ((predicted-g[:, :3])*ray).sum(-1) / ray.square().sum(-1)
            predicted = g[:, :3] + measured_depth.clamp(*CAMERA_Z_LIMITS)[:,None]*ray
            error = (predicted - target).norm(dim=-1).cpu().tolist()
            episodes[w["episode_index"]].extend(error)
            geometry.append(dict(window=w, error_metres=error))
    path = out / f"validation_{number}.json"
    write(path, dict(action_windows=rows, action_mae=float(np.mean([r["mae"] for r in rows])),
                     first_four=float(np.mean([r["first_four"] for r in rows])),
                     grip_surface_m=float(np.mean([np.mean(x) for x in episodes.values()])), grip_surface=geometry))
    return path


def train():
    from v229_wrist_depth_policy import train as native

    with patch.multiple(native, OUT=OUT, checked=checked, inputs=inputs, auxiliary=auxiliary, validate=validate):
        native.run()


def development(shard):
    from v216_contact_direct import production as contact
    from v221_surface_consistency import development as surface
    from v229_wrist_depth_policy import development as native

    results = BASE / "development"
    with (
        patch.multiple(native, BASE=BASE, OUT=results, PLAN=results/"plan.json", ARM=ARM, ASSETS=ASSETS,
                       TRAIN=OUT, checked=checked),
        patch.multiple(surface, BASE=BASE, OUT=results, PLAN=results/"plan.json", ARM=ARM, TRAIN=OUT,
                       LAST=15000, ASSETS=ASSETS, training_plan=checked, freeze=native.freeze,
                       summarize_candidate=native.summarize),
        patch.object(contact, "room", capacity),
    ):
        surface.execute(shard)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("freeze", "train", "development"))
    p.add_argument("--shard", type=int, choices=range(7))
    args = p.parse_args()
    if args.stage == "development":
        development(args.shard)
    else:
        {"freeze": freeze, "train": train}[args.stage]()
