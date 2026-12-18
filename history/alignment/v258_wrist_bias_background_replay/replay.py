"""Compare physical grasp stages in the first frozen attention OOD shard."""

from argparse import ArgumentParser
import os
from pathlib import Path
import sys

import numpy as np

from v33.common import ROOT, digest, now, sha, write
from v33.evaluate import array_hash
from v227_clean_metric_geometry.depth import read
from v243_target_approach import replay as archived
from v253_dino_wrist_action_bias import paired_prefix as bias


BASE = Path(__file__).resolve().parent
PLAN = BASE / "plan.json"
PREFIX = bias.OUT / "prefix_40_paired_action.json"
SHARDS = {"candidate": bias.OUT / "verified_shard1.json", "native": bias.ANCHOR.parent / "verified_shard1.json"}


def freeze():
    assert not PLAN.exists()
    pair = read(PREFIX)
    records = {arm: {r["case_id"]: r for r in read(path)["rows"]} for arm, path in SHARDS.items()}
    past = read(archived.PLAN)
    sources = {str(f): sha(f) for f in (Path(__file__), BASE / "REPLAY_CPU.sbatch", PREFIX, archived.PLAN, *SHARDS.values())}
    rows = []
    for paired in pair["rows"]:
        if paired["category"] != "Background Textures":
            continue
        key = paired["case_id"]
        original = past["cases"][key]
        arms = {arm: table[key] for arm, table in records.items()}
        assert original["success"] == arms["native"]["success"] and original["steps"] == arms["native"]["steps"]
        assert original["actions_sha256"] == arms["native"]["executed_action_array_sha256"]
        for field in ("trace", "init", "bddl"):
            path = original[field]
            assert sha(path) == past["sources"][path]
            sources[path] = past["sources"][path]
        for arm, row in arms.items():
            folder, start, _, _, _ = bias.state_and_command(row)
            assert row["success"] == paired[arm] and paired["policy_seed"] == row["policy_seed"]
            assert array_hash(np.load(folder / "initial_sim_state.npy", allow_pickle=False)) == start["post_warmup_simulator_state_sha256"]
            for name in ("initial_sim_state.npy", "actions.npy", "canonical_start_guard.json", "metadata.json"):
                f = folder / name
                sources[str(f)] = sha(f)
        assert read(Path(arms["native"]["metadata"]).with_name("canonical_start_guard.json"))["actual"] == read(
            Path(arms["candidate"]["metadata"]).with_name("canonical_start_guard.json"))["actual"]
        rows.append(dict(case=key, task=paired["task_index"], arms=arms,
                         original={k: original[k] for k in ("trace", "init", "bddl", "raw", "target")}))
    assert len(rows) == 8 and {r["task"] for r in rows} == {0, 1}
    plan = dict(utc=now(), existing_recorded_commands_only=True, rows=rows, sources=sources,
                scope="all background trials in first accepted Plus shard, paired native vs DINO attention")
    plan["identity_sha256"] = digest(plan)
    write(PLAN, plan)
    print(plan["identity_sha256"], flush=True)


def replay(env, original, row, exact_trace=None):
    import torch
    from robosuite.utils.transform_utils import quat2axisangle

    folder = Path(row["metadata"]).parent
    start = read(folder / "canonical_start_guard.json")["actual"]
    commands = np.load(folder / "actions.npy", allow_pickle=False)
    initial = torch.load(original["init"], map_location="cpu", weights_only=False)[row["init_state_id"]]
    assert array_hash(np.asarray(initial, dtype=np.float64)) == original["raw"]
    np.random.seed(row["policy_seed"])
    torch.manual_seed(row["policy_seed"])
    env.seed(row["policy_seed"])
    env.reset()
    env.set_init_state(initial)
    for _ in range(10):
        obs, _, _, _ = env.step([0, 0, 0, 0, 0, 0, -1])
    state = np.r_[obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"].copy()), obs["robot0_gripper_qpos"]].astype(np.float32)
    assert array_hash(state) == start["proprio_sha256"]
    archived_start = np.load(folder / "initial_sim_state.npy", allow_pickle=False)
    delta = float(np.max(np.abs(env.sim.get_state().flatten() - archived_start)))
    assert delta <= 1e-10
    trace = archived.Trace(env)
    target = trace.names.index(original["target"])
    trace.record(env, None)
    for step, command in enumerate(commands, 1):
        _, _, done, _ = env.step(command.tolist())
        trace.record(env, bool(command[6] > 0))
        if done:
            assert step == row["steps"]
    assert env.check_success() == bool(row["success"]) and len(trace.samples) == row["steps"] + 1
    if exact_trace is not None:
        assert trace.names == exact_trace["subjects"]
        for a, b in zip(trace.samples, exact_trace["samples"], strict=True):
            assert a[:2] == b[:2] and a[-1] == b[-1]
            np.testing.assert_allclose(a[2], b[2], rtol=0, atol=1e-8)
    positions = np.array([s[2] for s in trace.samples])
    movement = np.linalg.norm(positions - positions[0], axis=-1)
    contacts = [sample[1][target] for sample in trace.samples]
    goals = np.array([s[-1] for s in trace.samples], dtype=bool)
    return dict(success=row["success"], steps=row["steps"], target=original["target"], start_max_abs=delta,
                baseline_trace_verified=exact_trace is not None,
                first_any_reference_contact=next((i for i, x in enumerate(contacts) if x), None),
                first_bilateral_reference_contact=next((i for i, x in enumerate(contacts) if x == 3), None),
                reference_bilateral_steps=sum(x == 3 for x in contacts),
                max_subject_displacement_m=dict(zip(trace.names, movement.max(axis=0).tolist(), strict=True)),
                goals=trace.goals, final_goals=goals[-1].tolist(),
                first_goal_true=[next(iter(np.flatnonzero(y).tolist()), None) for y in goals.T])


def run(task):
    from simulator_logging import prepare_simulator_logging

    assert os.environ["CUDA_VISIBLE_DEVICES"] == "" and "SLURM_JOB_ID" in os.environ
    plan = read(PLAN)
    assert plan["identity_sha256"] == digest({k: v for k, v in plan.items() if k != "identity_sha256"})
    assert all(sha(f) == h for f, h in plan["sources"].items())
    os.environ["LIBERO_CONFIG_PATH"] = str(ROOT / "phase1/configs/libero")
    sys.path.insert(0, str(archived.VENDOR))
    out = BASE / f"CPU_{os.environ['SLURM_JOB_ID']}_t{task}"
    out.mkdir()
    prepare_simulator_logging(out)
    from libero.libero.envs.env_wrapper import ControlEnv

    records = {}
    for row in (r for r in plan["rows"] if r["task"] == task):
        result = {}
        original = row["original"]
        for label, record in row["arms"].items():
            env = ControlEnv(original["bddl"], has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False)
            try:
                result[label] = replay(env, original, record, read(original["trace"]) if label == "native" else None)
            finally:
                env.close()
        records[row["case"]] = result
        print("REPLAYED", row["case"], result, flush=True)
    assert len(records) == 4
    write(out / "completed.json", dict(status="completed", task=task, plan=plan["identity_sha256"], rows=records,
                                       policy_updates=0, new_policy_rollouts=0))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", action="store_true")
    parser.add_argument("--task", type=int, choices=(0, 1))
    args = parser.parse_args()
    freeze() if args.freeze else run(args.task)
