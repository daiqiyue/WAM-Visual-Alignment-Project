"""Evaluate a clean-trained wide visual head before the next planned grasp."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path
import os
import sys
from tempfile import TemporaryDirectory

import numpy as np

from research_week_20261204.first_grasp_gate import shadow
from research_week_20261204.later_grasp_gate.calibrate import CALIBRATION
from research_week_20261204.layout_support_diagnostic.closure_timing import read_bank

WIDE = CALIBRATION.parent.parent / "wide_clean_relocalization_20261207"
sys.path.insert(0, str(WIDE))
from fit import CAMERAS, SCENE, candidate_features, digest, infer, read, write
from prefix import ORIGINAL, models

ARMS = ("initial", "current_narrow", "wide")
CATEGORIES = ("Clean", "Background Textures")
PACKET = 8
AHEAD = 8


def freeze(path):
    plan = shadow.checked()
    fit = read(CALIBRATION)
    banks, _, clean_sources = read_bank()
    support = read(WIDE / "weights.json")["heads"]
    mapping = read(plan["mapping"])["instruction_map"]
    assert plan["new_policy_rollouts"] == fit["plus_training_inputs"] == 0
    schedules = defaultdict(dict)
    for entry in fit["attempts"]:
        tick = (entry["close"] - AHEAD) // PACKET * PACKET
        if tick > 0:
            schedules[int(entry["task"])][entry["episode"]] = (tick, entry["target"])
    sources = {str(k): v for k, v in clean_sources.items()}
    files = (Path(__file__), shadow.PLAN, CALIBRATION, SCENE, CAMERAS, ORIGINAL, WIDE / "fit.py",
             WIDE / "prefix.py", WIDE / "weights.json", WIDE / "independent.json")
    sources.update({str(p): digest(p) for p in files})
    selected = {}
    exclusions = {g: Counter() for g in CATEGORIES}
    for cid, item in sorted(plan["records"].items()):
        case = item["case"]
        group = case["category"]
        if group not in CATEGORIES:
            continue
        receipt = Path(item["receipt"])
        assert digest(receipt) == item["digest"]
        old = read(receipt)
        if old["choice"] != "retrieval":
            exclusions[group]["native_route"] += 1
            continue
        task = mapping[old["first"]["instruction"]]
        events = schedules[task]
        actions, initial = (receipt.with_name(n) for n in ("actions.npy", "initial_sim_state.npy"))
        for p in (actions, initial):
            assert digest(p) == old["assets"][p.name]
        tape = np.load(actions, allow_pickle=False)
        assert tape.shape == (old["steps"], 7)
        for tick in sorted({t for t, _ in events.values() if t < len(tape)}):
            donors = [e for e, grip in banks[task].items()
                      if len(grip) >= tick and np.array_equal(grip[:tick], tape[:tick, 6])]
            matching = {events.get(e) for e in donors}
            if len(matching) != 1 or None in matching:
                continue
            expected, role = matching.pop()
            if expected != tick or role not in support[str(task)]:
                continue
            sources.update({str(receipt): item["digest"],
                            str(actions): old["assets"][actions.name],
                            str(initial): old["assets"][initial.name]})
            selected[cid] = dict(case=case, category=group, task=task, role=role, tick=tick,
                                 donors=sorted(donors), receipt=str(receipt), actions=str(actions),
                                 initial=str(initial))
            break
        if cid not in selected:
            exclusions[group]["no_causal_next_target_consensus"] += 1
    counts = Counter(e["category"] for e in selected.values())
    assert all(counts[g]+sum(exclusions[g].values()) == 40 for g in CATEGORIES), (counts, exclusions)
    write(path, dict(source_hashes=sources, cases=selected, counts=counts, exclusions=exclusions,
                     arms=ARMS, motion_threshold_cm=1., intervention_threshold_cm=2.,
                     new_policy_rollouts=0, plus_training_inputs=0, protected_cases_read=0))
    print("Frozen counts", dict(counts), "by task", dict(Counter((e["category"], e["task"]) for e in selected.values())))


def evaluate(plan_path, out, shard, shards):
    from PIL import Image
    from expanded_plus.environment import bind_renderer, current_observation, hash_array, initialized, signature
    from research_week_20261204.grasp_offset_transfer.visual_fit import Vision, setup
    from research_week_20261204.local_grasp_likelihood.geometry import predict
    from research_week_20261204.scene_visual.vision import features

    plan = read(plan_path)
    assert plan["new_policy_rollouts"] == plan["plus_training_inputs"] == plan["protected_cases_read"] == 0
    for source, expected in plan["source_hashes"].items():
        local = Path(__file__) if source == "staged_replay_source" else Path(source)
        assert digest(local) == expected, source
    allocation = setup()
    encoder = Vision()
    wide, _ = models()
    narrow = read(ORIGINAL)["models"]
    scenes = read(SCENE)
    calibrations = read(CAMERAS)["camera_calibration"]

    def encode(obs):
        image, wrist, pose = current_observation(obs)
        views = [np.asarray(Image.fromarray(cam).resize((128, 128), Image.Resampling.BOX))
                 for cam in (image, wrist)]
        return encoder.grid(views).astype(np.float16), pose, [hash_array(x) for x in (image, wrist, pose)]

    def point(grid, pose, camera, head):
        pts = np.asarray(head["points"])
        return predict(features(grid, pose, camera, pts), np.asarray(head["prior"]), head["dino"]) @ pts

    entries, rows, errors = sorted(plan["cases"].items())[shard::shards], [], {}
    with TemporaryDirectory(dir=os.environ.get("SLURM_TMPDIR", "/tmp")) as temp:
        _, factory = bind_renderer(Path(temp) / "renderer")
        for cid, record in entries:
            old = read(record["receipt"])
            tape = np.load(record["actions"], allow_pickle=False)
            task, role = str(record["task"]), record["role"]
            camera = calibrations[old["first"]["instruction"]]["geometry"]
            anchor_head, = (r for r in scenes[task] if r["name"] == role and not r["fixed"])
            try:
                with initialized(factory, record["case"], 10) as (env, obs):
                    actual = signature(env, obs, record["case"])
                    assert actual == old["first"], sorted(k for k in actual if actual[k] != old["first"][k])
                    np.testing.assert_array_equal(env.get_sim_state(), np.load(record["initial"], allow_pickle=False))
                    geom = env.env.object_states_dict[role]
                    first_truth = np.asarray(geom.get_geom_state()["pos"]).copy()
                    grid, pose, _ = encode(obs)
                    anchor = point(grid, pose, camera, anchor_head)
                    for action in tape[:record["tick"]]:
                        obs, _, done, _ = env.step(action.tolist())
                        assert not (done or env.check_success()), "Archived trajectory ended inside prefix"
                    grid, pose, hashes = encode(obs)
                    local = point(grid, pose, camera, narrow[task][role])
                    points, head = wide[task][role]
                    fields, valid = candidate_features(grid, pose, camera, points)
                    broad, _, _ = infer(head, fields, valid, points, anchor)
                    truth = np.asarray(geom.get_geom_state()["pos"]).copy()
                positions = dict(initial=anchor, current_narrow=local, wide=broad)
                errors_cm = {k: float(100 * np.linalg.norm(v[:2] - truth[:2])) for k, v in positions.items()}
                rows.append(dict(case=cid, category=record["category"], task=int(task), role=role,
                                 tick=record["tick"], xy_motion_cm=float(100*np.linalg.norm((truth-first_truth)[:2])),
                                 wide_shift_cm=float(100*np.linalg.norm((broad-anchor)[:2])),
                                 error_cm=errors_cm, truth=truth.tolist(),
                                 positions={k: v.tolist() for k, v in positions.items()}, snap_sha256=hashes))
                print("Measured", cid, record["tick"], flush=True)
            except (AssertionError, RuntimeError, ValueError) as error:
                errors[cid] = repr(error)
                print("Replay error", cid, errors[cid], flush=True)
    write(out, dict(lock=digest(plan_path), job=allocation["JobId"], shard=shard, shards=shards,
                    rows=rows, errors=errors, new_policy_rollouts=0, plus_training_inputs=0, protected_cases_read=0))
    assert not errors, sorted(errors)


def main():
    parser = ArgumentParser()
    parser.add_argument("mode", choices=("freeze", "evaluate"))
    parser.add_argument("plan", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    args = parser.parse_args()
    if args.mode == "freeze":
        freeze(args.plan)
    else:
        evaluate(args.plan, args.out, args.shard, args.shards)


if __name__ == "__main__":
    main()

