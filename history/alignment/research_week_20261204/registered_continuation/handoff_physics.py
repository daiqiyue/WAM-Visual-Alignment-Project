"""Replay both archived continuations and measure task state at their common handoff."""

from argparse import ArgumentParser
from collections import Counter
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from ..camera_geometry_gate.qualify import read, sha, write
from ..clean_appearance_router import official_failure_replay as physics
from ..placement_pose_retrieval import live


HERE = Path(__file__).resolve().parent
PLAN = HERE / "physics_lock.json"
WORKERS = 5


def freeze():
    experiment, report = HERE/"experiment_lock.json", HERE/"verified.json"
    data, design = read(report), read(experiment)
    assert data["lock"] == sha(experiment) and len(data["rows"]) == 60
    assert data["new_rollouts"] == 33 and data["plus_training_inputs"] == 0
    reset_receipt = Path(read(live.LOCK)["reset"])
    resets = reset_receipt.with_name("resets.jsonl")
    assert read(reset_receipt)["raw"] == sha(resets)
    cases = {r["case"]: r["case_spec"] for r in map(json.loads, resets.read_text().splitlines())}
    files = [experiment, report, live.LOCK, reset_receipt, resets, Path(__file__),
             HERE/"PHYSICS.sbatch", Path(physics.__file__)]
    selected = {}
    for row in data["rows"]:
        if not row["warped_steps"]:
            continue
        cid = row["case"]
        corrected = Path(row["receipt"])
        note = corrected.with_name("continuation.json")
        intervention = read(note)
        assert read(corrected)["continuation"] == sha(note)
        assert intervention["warped_steps_executed"] == row["warped_steps"]
        split = intervention["equal_retrieval_prefix"]
        actors = {}
        for name, receipt in (("first_only", Path(design["cases"][cid]["reference"])), ("through_native", corrected)):
            item = read(receipt)
            assert item["case"] == cid and item["steps"] > split > 0
            assert item["success"] == bool(row["baseline"] if name == "first_only" else row["success"])
            actions, initial = (receipt.with_name(f) for f in ("actions.npy", "initial_sim_state.npy"))
            assert all(sha(p) == item["assets"][p.name] for p in (actions, initial))
            actors[name] = dict(receipt=str(receipt), actions=str(actions), initial=str(initial))
            files.extend([receipt, actions, initial])
        selected[cid] = dict(case=cases[cid], common_prefix=split, actors=actors)
        files.append(note)
    assert len(selected) == data["groups"]["viewpoint"]["entered_warp"]
    write(PLAN, dict(sources={str(p): sha(p) for p in files}, cases=selected,
                     selection="Every case with executed aligned native commands", new_policy_rollouts=0,
                     plus_training_inputs=0))


def observe(trace, handoff, describe):
    pairs = np.asarray([row[-1] for row in trace.samples], dtype=bool)
    hands = np.asarray([row[1] for row in trace.samples])
    sites = np.asarray([row[2] for row in trace.samples])
    assert len(pairs) > handoff
    progress = describe(trace)
    for column, goal in enumerate(progress["predicates"]):
        goal.update(at_handoff=bool(pairs[handoff, column]),
                    ever_after_handoff=bool(np.any(pairs[handoff+1:, column])))
    progress["prefix"] = dict(goals=pairs[:handoff+1].tolist(), hands=hands[:handoff+1].tolist(),
                              sites=sites[:handoff+1].tolist())
    return progress


def replay_worker(root, worker):
    import torch
    from expanded_plus.protocol import CONFIG, VENDOR
    from simulator_logging import prepare_simulator_logging

    assert os.environ["CUDA_VISIBLE_DEVICES"] == "" and os.environ["MUJOCO_GL"] == "disable"
    lock = read(PLAN)
    assert all(sha(Path(path)) == value for path, value in lock["sources"].items())
    out = root/f"worker_{worker}"
    out.mkdir()
    prepare_simulator_logging(out)
    torch.set_num_threads(1)
    sys.path.insert(0, str(VENDOR))
    os.environ["LIBERO_CONFIG_PATH"] = str(CONFIG)
    from libero.libero.envs import env_wrapper

    assert Path(env_wrapper.__file__).resolve().is_relative_to(VENDOR)
    original = physics.progress
    results = {}
    for cid, item in sorted(lock["cases"].items())[worker::WORKERS]:
        boundary = item["common_prefix"]
        with patch.object(physics, "progress", lambda trace: observe(trace, boundary, original)):
            arms = {arm: physics.replay(item["case"], assets, env_wrapper.ControlEnv)
                    for arm, assets in item["actors"].items()}
        prefix = arms["first_only"].pop("prefix")
        assert arms["through_native"].pop("prefix") == prefix
        results[cid] = dict(common_prefix=boundary, arms=arms)
        print("Reproduced both archived trajectories and every pre-handoff state", cid, flush=True)
    write(out/"verified.json", dict(lock=sha(PLAN), cases=results))


def report(root):
    plan = read(PLAN)
    files = [root/f"worker_{i}/verified.json" for i in range(WORKERS)]
    pairs = {}
    for f in files:
        evidence = read(f)
        assert evidence["lock"] == sha(PLAN) and pairs.keys().isdisjoint(evidence["cases"])
        pairs.update(evidence["cases"])
    assert pairs.keys() == plan["cases"].keys()
    counts = Counter()
    for case in pairs.values():
        arms = case["arms"]
        if all(row["outcome"] for row in arms.values()):
            counts["both_completed"] += 1
            continue
        if any(row["outcome"] for row in arms.values()):
            counts["discordant_outcome"] += 1
            continue
        counts["both_failed"] += 1
        original = arms["first_only"]["predicates"]
        candidate = arms["through_native"]["predicates"]
        assert [r["at_handoff"] for r in original] == [r["at_handoff"] for r in candidate]
        counts["shared_failures_any_goal_achieved_at_handoff"] += any(r["at_handoff"] for r in original)
        counts["shared_failures_same_terminal_goal_state"] += ([r["at_end"] for r in original] == [r["at_end"] for r in candidate])
        for arm, predicates in (("original", original), ("aligned", candidate)):
            counts[f"{arm}_goals_achieved_at_handoff"] += sum(r["at_handoff"] for r in predicates)
            counts[f"{arm}_handoff_goals_lost_at_terminal"] += sum(r["at_handoff"] and not r["at_end"] for r in predicates)
            counts[f"{arm}_unmet_at_handoff_then_ever_reached"] += sum(not r["at_handoff"] and r["ever_after_handoff"] for r in predicates)
    write(root/"verified.json", dict(lock=sha(PLAN), rows=pairs, counts=counts,
                                    replays=2*len(pairs), new_policy_rollouts=0, plus_training_inputs=0))
    print(dict(counts), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("freeze", "replay", "report"))
    parser.add_argument("--root", type=Path)
    parser.add_argument("--worker", type=int)
    args = parser.parse_args()
    if args.mode == "freeze":
        freeze()
    elif args.mode == "replay":
        replay_worker(args.root, args.worker)
    else:
        report(args.root)
