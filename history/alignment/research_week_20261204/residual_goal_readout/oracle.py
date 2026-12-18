"""Assess physical re-entry into clean placement fragments after an archived handoff."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
import os
import random
import sys

import numpy as np
from scipy.spatial.transform import Rotation

from ..camera_geometry_gate.qualify import read, sha, write
from .handoff_budget import BANK, HANDOFF, HERE, PHYSICS, REGISTERED, STEP_LIMIT, TERMINAL, placement_suffix


LOCK = HERE / "oracle_lock.json"
WORKERS = 4


def freeze():
    physical = read(PHYSICS)
    inventory = read(TERMINAL)
    assert physical["plus_training_inputs"] == inventory["plus_inputs"] == 0
    assert inventory["unique_training_episodes"] == 308
    audit = read(HERE/"handoff_budget.json")
    assert all(sha(Path(p)) == h for p, h in audit["sources"].items())
    replay = read(REGISTERED/"physics_lock.json")
    assert physical["lock"] == sha(REGISTERED/"physics_lock.json")
    view = {r["case"]: r["bank_task"] for r in read(HANDOFF)["rows"]}
    cases = {}
    sources = [Path(__file__), HERE/"oracle_protocol.md", HERE/"ORACLE.sbatch", HERE/"handoff_budget.py",
               HERE/"handoff_budget.json", REGISTERED/"physics_lock.json", PHYSICS, TERMINAL, HANDOFF,
               HERE.parent/"scene_visual/commands.py", HERE.parent/"scene_registered_demo/run.py",
               HERE.parent/"placement_settle/bank.py"]
    for cid, row in read(PHYSICS)["rows"].items():
        if row["arms"]["first_only"]["outcome"]:
            continue
        assert not row["arms"]["through_native"]["outcome"]
        paths = replay["cases"][cid]["actors"]["first_only"]
        for path in paths.values():
            assert sha(Path(path)) == replay["sources"][path]
            sources.append(Path(path))
        truth = row["arms"]["first_only"]["predicates"]
        assert [r["at_handoff"] for r in truth] == [r["at_handoff"] for r in row["arms"]["through_native"]["predicates"]]
        cases[cid] = dict(case=replay["cases"][cid]["case"], task=view[cid], prefix=row["common_prefix"],
                          paths=paths, goals=truth)
    assert len(cases) == 8
    for task in {r["task"] for r in cases.values()}:
        folder = BANK / f"task_{task}"
        proof, dataset = folder/"verified.json", folder/"library.npz"
        assert read(proof)["bank"] == sha(dataset)
        sources.extend((proof, dataset))
    write(LOCK, dict(sources={str(p): sha(p) for p in sources}, cases=cases,
          original_clean_donors=True, privileged_physics=True, plus_training_inputs=0, rollout_scores=0))


def donor_fragments(task):
    folder = BANK / f"task_{task}"
    inventory = read(folder/"verified.json")
    result = defaultdict(list)
    with np.load(folder/"library.npz", allow_pickle=False) as bank:
        for row in read(TERMINAL)["rows"]:
            if row["task"] != task:
                continue
            e = row["episode"]
            assert e in inventory["train_ids"]
            command, pose, points = (bank[f"e{e}_{name}"] for name in ("cmd", "pose", "points"))
            xy = dict(zip(inventory["names"], points, strict=True))
            for event in row["qualifying"]:
                duration = placement_suffix(command, event)
                if not duration:
                    continue
                end = event["first_sustained_support"]
                begin = end - 1 - duration["approach_steps"]
                goal = event["goal"]
                joint = np.stack([xy[k] for k in goal[1:]])
                assert 0 <= begin < end <= len(command) and len(joint) == 2
                result[tuple(goal)].append(dict(e=e, start=begin, stop=end, pose=pose[begin:end].copy(),
                                                cmd=command[begin:end].copy(), points=joint))
    return result


def choose(fragments, wrist, actual, budget):
    from ..scene_registered_demo.run import choose as choose_near

    possible = [f for f in fragments if len(f["cmd"]) <= budget]
    return choose_near(possible, wrist, actual) if possible else None


def perform(spec, environment, library, destination):
    import torch
    from expanded_plus.environment import official_state
    from evaluation_exposure.smoke_layout_reset import WARMUP, digest_array
    from robosuite.utils.transform_utils import quat2axisangle
    from ..placement_settle.bank import position
    from ..scene_registered_demo.run import displacement
    from ..scene_visual.commands import commands

    case, handoff = spec["case"], spec["prefix"]
    receipt = read(Path(spec["paths"]["receipt"]))
    archived = np.load(spec["paths"]["actions"], allow_pickle=False)
    assert receipt["steps"] == len(archived) == STEP_LIMIT and not receipt["success"]
    random.seed(case["seed"])
    np.random.seed(case["seed"])
    torch.manual_seed(case["seed"])
    env = environment(bddl_file_name=case["virtual_bddl"], has_renderer=False, has_offscreen_renderer=False,
                      use_camera_obs=False)
    try:
        assert env.noise == case["expected_noise_code"]
        env.noise = 0
        env.seed(case["seed"])
        env.reset()
        env.set_init_state(official_state(case))
        for _ in range(10):
            obs, _, _, _ = env.step(WARMUP)
        start = env.get_sim_state()
        np.testing.assert_array_equal(start, np.load(spec["paths"]["initial"], allow_pickle=False))
        assert digest_array(start) == receipt["first"]["post_warmup_simulator_state_sha256"]
        for action in archived[:handoff]:
            obs, _, done, _ = env.step(action.tolist())
            assert not done and not env.check_success()
        goals = [tuple(g["goal"]) for g in spec["goals"]]

        def goal_state():
            return [bool(env.env._eval_predicate(g)) for g in goals]

        def proprio():
            return np.r_[obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"].copy()),
                         obs["robot0_gripper_qpos"]]

        before = goal_state()
        assert before == [g["at_handoff"] for g in spec["goals"]]
        protected = before.copy()
        actions, attempts, tried = [], [], set()
        finished = False
        while not finished and len(actions) + handoff < STEP_LIMIT:
            budget = STEP_LIMIT-handoff-len(actions)
            if not all(now or not prior for now, prior in zip(goal_state(), protected, strict=True)):
                break
            remaining = [goal for goal, satisfied in zip(goals, goal_state(), strict=True)
                         if not satisfied and goal not in tried and goal[0].lower() in ("in", "on")]
            selected, target, anchor = None, None, None
            wrist = proprio()
            for goal in remaining:
                points = np.stack([position(env, name) for name in goal[1:]])
                selected = choose(library.get(goal, []), wrist, points, budget)
                if selected:
                    target, anchor = goal, points
                    break
            if selected is None:
                break
            tried.add(target)
            path = selected["pose"][:, :3]
            shift = displacement(path, np.vstack([path[0], selected["points"]]), np.vstack([wrist[:3], anchor]))
            begin = handoff + len(actions)
            for k in range(0, len(path), 8):
                packet = commands(selected, shift, proprio(), k)
                packet[:, 6] = np.where(packet[:, 6] < .5, 1, -1)
                for action in packet:
                    obs, _, done, _ = env.step(action.tolist())
                    actions.append(action.copy())
                    finished = bool(done or env.check_success()) or (len(actions) + handoff == STEP_LIMIT)
                    if finished:
                        break
                if finished:
                    break
            at_end = goal_state()
            attempts.append(dict(goal=target, episode=selected["e"], donor_window=[selected["start"], selected["stop"]],
                                 trial_window=[begin, handoff+len(actions)], goal_achieved=at_end[goals.index(target)]))
            if not attempts[-1]["goal_achieved"]:
                break
            protected = [previous or current for previous, current in zip(protected, at_end, strict=True)]
        after = goal_state()
        assert bool(env.check_success()) == all(after)
        movements = np.asarray(actions, dtype=np.float64).reshape(-1, 7)
        np.save(destination/"suffix.npy", movements, allow_pickle=False)
        return dict(case=case["case_id"], handoff=handoff, goals=goals, before=before, after=after,
                    recovered=sum(not x and y for x, y in zip(before, after, strict=True)),
                    dropped=sum(x and not y for x, y in zip(before, after, strict=True)),
                    success=bool(env.check_success()), attempts=attempts, suffix=sha(destination/"suffix.npy"),
                    original_success=False, privileged_physics=True, rollout_scores=0)
    finally:
        env.close()


def worker(root, shard):
    import torch
    from expanded_plus.protocol import CONFIG, VENDOR
    from simulator_logging import prepare_simulator_logging

    assert os.environ["CUDA_VISIBLE_DEVICES"] == "" and os.environ["MUJOCO_GL"] == "disable"
    plan = read(LOCK)
    assert all(sha(Path(k)) == v for k, v in plan["sources"].items())
    torch.set_num_threads(1)
    out = root/f"worker_{shard}"
    out.mkdir()
    prepare_simulator_logging(out)
    os.environ["LIBERO_CONFIG_PATH"] = str(CONFIG)
    sys.path.insert(0, str(VENDOR))
    from libero.libero.envs import env_wrapper

    assert Path(env_wrapper.__file__).resolve().is_relative_to(VENDOR)
    libraries = {}
    for cid, entry in sorted(plan["cases"].items())[shard::WORKERS]:
        task = entry["task"]
        if task not in libraries:
            libraries[task] = donor_fragments(task)
        run = out/cid
        run.mkdir()
        result = perform(entry, env_wrapper.ControlEnv, libraries[task], run)
        write(run/"verified.json", result)
        print("Verified privileged residual placement", cid, len(result["attempts"]),
              result["recovered"], result["success"], flush=True)


def report(root):
    plans = read(LOCK)
    paths = sorted(root.glob("worker_*/*/verified.json"))
    rows = [read(p) for p in paths]
    assert len(paths) == len(plans["cases"]) == 8
    assert {r["case"] for r in rows} == plans["cases"].keys()
    assert all(r["suffix"] == sha(p.with_name("suffix.npy")) for r, p in zip(rows, paths, strict=True))
    totals = dict(cases=len(rows), with_attempt=sum(bool(r["attempts"]) for r in rows),
                  with_recovered_goal=sum(r["recovered"] > 0 for r in rows),
                  newly_achieved_goals=sum(r["recovered"] for r in rows),
                  cases_with_lost_goal=sum(r["dropped"] > 0 for r in rows),
                  whole_task_success=sum(r["success"] for r in rows))
    write(root/"verified.json", dict(lock=sha(LOCK), rows=rows, totals=totals, new_policy_scores=0,
          plus_training_inputs=0, sources={str(p): sha(p) for p in paths}))
    print(totals, flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "worker", "report"))
    parser.add_argument("--root", type=Path)
    parser.add_argument("--shard", type=int)
    args = parser.parse_args()
    if args.stage == "freeze":
        freeze()
    elif args.stage == "worker":
        worker(args.root, args.shard)
    else:
        report(args.root)
