"""Isolate visual sensitivity of the first action block from rollout feedback."""

from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

from v33.common import now, sha, write


BASE = Path(__file__).resolve().parent
SOURCE = BASE.parent / "v349_fixed_endpoint_progress/v2_shards_0123456.json"
ARMS = ("v2", "matched_native", "common_10k")
SENSITIVITY = ("translation_rms", "rotation_rms", "gripper_fraction_changed")
STATE_FIELDS = ("post_warmup_simulator_state_sha256", "proprio_sha256", "instruction")


def read(path):
    return json.loads(Path(path).read_text())


def action_block(record):
    root = Path(record.get("video", record.get("candidate_video"))).parent
    guard_path = root / "canonical_start_guard.json"
    trace_path = root / "action_trace.jsonl"
    array_path = root / "actions.npy"
    state_path = root / "initial_sim_state.npy"
    guard = read(guard_path)
    assert guard["passed"] and guard["actual"] == read(guard["canonical"])
    state = np.load(state_path, allow_pickle=False)
    assert hashlib.sha256(state.tobytes()).hexdigest() == guard["actual"][STATE_FIELDS[0]]
    with trace_path.open() as input_file:
        trace = json.loads(input_file.readline())
    assert trace["chunk"] == trace["counter_before"] == 0 and trace["all_finite"]
    assert trace["video_seed"] == record["policy_seed"] and trace["action_seed"] == record["policy_seed"] + 1
    action = np.load(array_path, allow_pickle=False)[:8]
    assert action.shape == (8, 7) and np.isfinite(action).all()
    assert np.isin(action[:, 6], (-1, 1)).all()
    planner = action.copy()
    # Restore the planner's 0/1 gripper format before verifying its hash.
    planner[:, 6] = planner[:, 6] < 0
    assert hashlib.sha256(planner.tobytes()).hexdigest() == trace["action_sha256"]
    if "executed_action_array_sha256" in record:
        assert sha(array_path) == record["executed_action_array_sha256"]
    return guard["actual"], action.astype(np.float64), {str(f): sha(f) for f in (guard_path, trace_path, array_path, state_path)}


def differences(clean, plus):
    d = clean - plus
    return np.array([np.sqrt(np.square(d[:, :3]).mean()),
                     np.sqrt(np.square(d[:, 3:6]).mean()), (d[:, 6] != 0).mean()])


def analyze(records, arms, source_hashes, destination):
    assert len(records) == len(arms) * 140 and len(set(arms)) == len(arms)
    data = {}
    sources = dict(source_hashes)
    for row in records:
        arm, case = row["arm"], row["case_id"]
        assert arm in arms
        state, command, hashes = action_block(row)
        data[(arm, case)] = row, state, command
        sources.update(hashes)
    assert len(data) == len(arms) * 140
    clean_ids = {(r["task_index"], r["init_state_id"], r["policy_seed"]): r["case_id"]
                 for r, _, _ in data.values() if r["arm"] == arms[0] and r["suite"] == "clean"}
    plus_ids = [r["case_id"] for r, _, _ in data.values() if r["arm"] == arms[0] and r["suite"] == "plus"]
    assert len(clean_ids) == 20 and len(plus_ids) == 120
    observed, excluded = [], []
    for case in plus_ids:
        row, state, _ = data[(arms[0], case)]
        anchor = clean_ids[(row["task_index"], row["init_state_id"], row["policy_seed"])]
        _, clean_state, _ = data[(arms[0], anchor)]
        plus_states = [data[(arm, case)][1] for arm in arms]
        clean_states = [data[(arm, anchor)][1] for arm in arms]
        assert all(s == state for s in plus_states) and all(s == clean_state for s in clean_states)
        unequal = [k for k in STATE_FIELDS if state[k] != clean_state[k]]
        if unequal:
            excluded.append(dict(case=case, category=row["category"], fields=unequal))
            continue
        observed_changes = [k for k in ("image_sha256", "wrist_sha256") if state[k] != clean_state[k]]
        values = {}
        for arm in arms:
            r, _, plus_actions = data[(arm, case)]
            _, _, clean_actions = data[(arm, anchor)]
            values[arm] = dict(success=r["success"], values=differences(clean_actions, plus_actions).tolist())
        observed.append(dict(case=case, clean_case=anchor, task=row["task_index"],
                             category=row["category"], visual_changes_at_reset=observed_changes, arms=values))
    assert len(observed) + len(excluded) == 120
    summary = {}
    groups = sorted({r["category"] for r in observed})
    for group in ["all", *groups]:
        applicable = [r for r in observed if group == "all" or r["category"] == group]
        by_task = defaultdict(list)
        for row in applicable:
            by_task[row["task"]].append([row["arms"][arm]["values"] for arm in arms])
        values = np.stack([np.mean(rows, axis=0) for rows in by_task.values()])
        interval_draws = np.random.default_rng(352).integers(len(values), size=(10000, len(values)))
        comparisons = {}
        for idx, ref in enumerate(arms[1:], start=1):
            delta = values[:, 0] - values[:, idx]
            limits = np.quantile(delta[interval_draws].mean(axis=1), [.025, .975], axis=0).T
            comparisons[ref] = {k: dict(mean=float(delta[:, j].mean()), task_interval95=limits[j].tolist())
                                for j, k in enumerate(SENSITIVITY)}
        summary[group] = dict(cases=len(applicable), tasks=len(values),
            equal_task_means={a: dict(zip(SENSITIVITY, values[:, j].mean(0).tolist(), strict=True))
                              for j, a in enumerate(arms)}, contrasts=comparisons)
    assert not destination.exists()
    write(destination, dict(utc=now(), source_scope="existing fixed development, first executed block only",
         new_rollouts=0, new_training=0, verified_action_hashes=len(data), observed=observed, excluded=excluded,
         metrics=summary, source_sha256=sources))
    print("SAME_PHYSICS_First_ACTION_COUNTS",len(observed),len(excluded),flush=True)
    for name, result in summary.items():
        print(name, result["cases"], result["equal_task_means"], flush=True)


def main():
    proof = read(SOURCE)
    assert proof["full_fixed_development"] and proof["original_clean_training_only"]
    assert all(sha(f) == h for f, h in proof["source_sha256"].items())
    analyze(proof["verified_rows"], ARMS, {str(SOURCE): sha(SOURCE)}, BASE / "verified.json")


if __name__ == "__main__":
    main()
