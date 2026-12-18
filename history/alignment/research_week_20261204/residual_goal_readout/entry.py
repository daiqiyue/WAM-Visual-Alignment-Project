"""Test a staged entry without changing which clean fragment attempts the remaining goal."""

from argparse import ArgumentParser
from pathlib import Path
import os
import random
import sys

import numpy as np
from scipy.spatial.transform import Rotation

from ..camera_geometry_gate.qualify import read, sha, write
from . import oracle


HERE = oracle.HERE
PLAN = HERE/"entry_lock.json"
WORKERS = 4
MIN_ENTRY = 12
MAX_ENTRY = 60
HEIGHT_MARGIN = .035


def freeze(source, trace):
    before, diagnostic = read(source), read(trace)
    assert before["lock"] == sha(oracle.LOCK) and diagnostic["sha256"] == sha(source)
    assert diagnostic["new_policy_scores"] == before["new_policy_scores"] == 0
    assert diagnostic["counts"]["attempts"] == 7 and diagnostic["counts"]["stable_target_grasp"] == 0
    assert all(sha(Path(p)) == h for p, h in before["sources"].items())
    files = [Path(__file__), HERE/"entry_protocol.md", HERE/"ENTRY.sbatch", source, trace, oracle.LOCK]
    selected = {}
    for r in before["rows"]:
        assert len(r["attempts"]) <= 1
        attempt = next(iter(r["attempts"]), None)
        selected[r["case"]] = attempt
    assert len(selected) == 8
    write(PLAN, dict(sources={str(p): sha(p) for p in files}, attempts=selected, new_policy_scores=0,
          plus_training_inputs=0, min_entry=MIN_ENTRY, max_entry=MAX_ENTRY, clearance_m=HEIGHT_MARGIN))


def aligned_pose(wrist, reference):
    rotation = (Rotation.from_rotvec(reference[3:6])*Rotation.from_rotvec(wrist[3:6]).inv()).as_rotvec()
    translation = reference[:3] - wrist[:3]
    return translation, rotation


def approach_waypoints(wrist, donor, object_shift):
    entry = donor["pose"][0,:6].copy()
    entry[:3] += object_shift
    height = max(wrist[2], float(donor["pose"][:32,2].max()+object_shift[2]), entry[2]) + HEIGHT_MARGIN
    lift = wrist[:6].copy()
    lift[2] = height
    overhead = entry.copy()
    overhead[2] = height
    return (lift, overhead, entry)


def run_case(entry, selection, environment, bank, directory):
    import torch
    from expanded_plus.environment import official_state
    from evaluation_exposure.smoke_layout_reset import WARMUP, digest_array
    from robosuite.utils.transform_utils import quat2axisangle
    from ..placement_settle.bank import position
    from ..scene_registered_demo.run import displacement
    from ..scene_visual.commands import commands

    case, prefix = entry["case"], entry["prefix"]
    spec = read(Path(entry["paths"]["receipt"]))
    old = np.load(entry["paths"]["actions"], allow_pickle=False)
    assert len(old) == oracle.STEP_LIMIT and not spec["success"]
    goals = [tuple(g["goal"]) for g in entry["goals"]]
    initial = [g["at_handoff"] for g in entry["goals"]]
    donor = None
    if selection:
        role = tuple(selection["goal"])
        donor, = [d for d in bank[role] if d["e"] == selection["episode"]
                  and [d["start"], d["stop"]] == selection["donor_window"]]
    command_count = len(donor["cmd"]) if donor is not None else 0
    available = min(MAX_ENTRY, oracle.STEP_LIMIT-prefix-command_count)
    if donor is None or available < MIN_ENTRY:
        return dict(case=case["case_id"], status="no_budget", available=available, goals=goals, before=initial,
                    after=initial, task_completed=False, entry_actions=0, fragment_actions=0, privileged_physics=True)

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
        state = env.get_sim_state()
        np.testing.assert_array_equal(state, np.load(entry["paths"]["initial"], allow_pickle=False))
        assert digest_array(state) == spec["first"]["post_warmup_simulator_state_sha256"]
        for action in old[:prefix]:
            obs, _, done, _ = env.step(action.tolist())
            assert not (done or env.check_success())
        assert old[prefix-1, 6] == -1

        def completed():
            return [bool(env.env._eval_predicate(g)) for g in goals]

        def wrist():
            return np.r_[obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"].copy()), obs["robot0_gripper_qpos"]]

        assert completed() == initial
        actions = []
        status = "entry_timeout"
        current_points = np.stack([position(env, k) for k in role[1:]])
        for waypoint in approach_waypoints(wrist(), donor, current_points[0]-donor["points"][0]):
            while True:
                dp, dr = aligned_pose(wrist(), waypoint)
                if np.linalg.norm(dp) <= .012 and np.linalg.norm(dr) <= .14:
                    break
                if len(actions) >= available:
                    break
                command = np.r_[np.clip(.25*np.r_[dp/.05, dr/.5], -.4, .4), -1.]
                actions.append(command)
                obs, _, done, _ = env.step(command.tolist())
                if any(before and not after for before, after in zip(initial, completed(), strict=True)):
                    status = "lost_goal_during_entry"
                    break
                if done or env.check_success():
                    status = "terminated_during_entry"
                    break
            last_dp, last_dr = aligned_pose(wrist(), waypoint)
            if status != "entry_timeout" or np.linalg.norm(last_dp) > .012 or np.linalg.norm(last_dr) > .14:
                break
        else:
            status = "fragment_executed"
        n_entry = len(actions)
        if status == "fragment_executed":
            initial_wrist = wrist()
            anchor = np.stack([position(env, k) for k in role[1:]])
            xyz = donor["pose"][:, :3]
            shift = displacement(xyz, np.vstack([xyz[0], donor["points"]]), np.vstack([initial_wrist[:3], anchor]))
            for k in range(0, len(xyz), 8):
                packet = commands(donor, shift, wrist(), k)
                packet[:, 6] = np.where(packet[:, 6] < .5, 1, -1)
                for action in packet:
                    actions.append(action.copy())
                    obs, _, done, _ = env.step(action.tolist())
                    if done or env.check_success():
                        break
                if done or env.check_success():
                    break
        assert prefix+len(actions) <= oracle.STEP_LIMIT
        np.save(directory/"suffix.npy", np.asarray(actions).reshape(-1, 7), allow_pickle=False)
        after = completed()
        assert bool(env.check_success()) == all(after)
        return dict(case=case["case_id"], status=status, available=available, goals=goals, before=initial,
                    after=after, task_completed=bool(env.check_success()), entry_actions=n_entry,
                    fragment_actions=len(actions)-n_entry, original_target=role,
                    suffix=sha(directory/"suffix.npy"), privileged_physics=True)
    finally:
        env.close()


def step(root, worker):
    import torch
    from expanded_plus.protocol import CONFIG, VENDOR
    from simulator_logging import prepare_simulator_logging

    assert os.environ["CUDA_VISIBLE_DEVICES"] == "" and os.environ["MUJOCO_GL"] == "disable"
    plan, old = read(PLAN), read(oracle.LOCK)
    assert all(sha(Path(p)) == h for p, h in {**plan["sources"], **old["sources"]}.items())
    out = root/f"worker_{worker}"
    out.mkdir()
    prepare_simulator_logging(out)
    torch.set_num_threads(1)
    sys.path.insert(0, str(VENDOR))
    os.environ["LIBERO_CONFIG_PATH"] = str(CONFIG)
    from libero.libero.envs import env_wrapper

    banks = {}
    for cid, selection in sorted(plan["attempts"].items())[worker::WORKERS]:
        spec = old["cases"][cid]
        task = spec["task"]
        if task not in banks:
            banks[task] = oracle.donor_fragments(task)
        folder = out/cid
        folder.mkdir()
        result = run_case(spec, selection, env_wrapper.ControlEnv, banks[task], folder)
        write(folder/"verified.json", result)
        print(cid, result["status"], result["before"], result["after"], flush=True)


def verify(root):
    rows = []
    for path in sorted(root.glob("worker_*/*/verified.json")):
        row = read(path)
        assert row["case"] == path.parent.name and row["privileged_physics"]
        if row["status"] == "no_budget":
            assert row["entry_actions"] == row["fragment_actions"] == 0
        else:
            suffix = path.parent/"suffix.npy"
            assert sha(suffix) == row["suffix"]
            assert np.load(suffix, allow_pickle=False).shape == (row["entry_actions"]+row["fragment_actions"], 7)
        rows.append(row)
    assert {r["case"] for r in rows} == read(PLAN)["attempts"].keys() and len(rows) == 8
    movements = [r for r in rows if r["status"] != "no_budget"]
    totals = dict(cases=len(rows), interventions=len(movements),
                  valid_entries=sum(r["status"] == "fragment_executed" for r in rows),
                  cases_with_gain=sum(any(not b and a for b,a in zip(r["before"],r["after"], strict=True)) for r in rows),
                  cases_with_loss=sum(any(b and not a for b,a in zip(r["before"],r["after"], strict=True)) for r in rows),
                  complete=sum(r["task_completed"] for r in rows))
    write(root/"verified.json", dict(lock=sha(PLAN), totals=totals, rows=rows, plus_training_inputs=0,
                                     new_policy_scores=0))
    print(totals, flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("freeze", "step", "verify"))
    cli.add_argument("--source", type=Path)
    cli.add_argument("--trace", type=Path)
    cli.add_argument("--root", type=Path)
    cli.add_argument("--shard", type=int)
    args = cli.parse_args()
    if args.mode == "freeze":
        freeze(args.source, args.trace)
    elif args.mode == "step":
        step(args.root, args.shard)
    else:
        verify(args.root)
