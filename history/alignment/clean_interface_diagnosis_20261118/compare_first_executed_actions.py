"""Reanalyze saved clean development rollouts without running a policy."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
ALIGNMENT = HERE.parent
SOURCES = {
    "learned32": ("v67_arps/results/rollouts.csv", "none"),
    "restored784": ("v69_native_regression/paired_clean_results.csv", None),
    "native784_5k": ("v100_native_relation_evaluation/full_results/rollouts.csv", "none"),
    "scratch_head_20k": ("v112_fresh_head_evaluation/clean_results/rollouts.csv", "fresh_head"),
}


def read_json(path):
    return json.loads(path.read_text())


def first_chunk(row):
    metadata_path = Path(row["metadata"])
    directory = metadata_path.parent
    metadata = read_json(metadata_path)
    checkpoint = row["checkpoint_sha256"]
    assert metadata["case_id"] == row["case_id"] and metadata["checkpoint_sha256"] == checkpoint
    assert metadata["status"] == "completed" and metadata["replan_steps"] == 8
    assert metadata["reset_and_all_chunk_seeds_verified"] and not metadata["exceptions"]
    expected_success = int(row.get("success", row.get("native_restored_success")))
    assert int(metadata["success"]) == expected_success
    guard = read_json(directory / "canonical_start_guard.json")
    assert guard["passed"] and guard["actual"]["post_warmup_simulator_state_sha256"]
    reset = read_json(directory / "reset.json")
    assert reset["counter"] == reset["action_chunk_index"] == reset["reference_cache_entries_after"] == 0
    with (directory / "action_trace.jsonl").open() as stream:
        trace = json.loads(stream.readline())
    assert trace["chunk"] == trace["counter_before"] == 0
    assert trace["shape"] == [8, 7] and trace["all_finite"]
    assert trace["video_seed"] == reset["RNG_seed"] and trace["action_seed"] == trace["video_seed"] + 1
    actions_path = directory / "actions.npy"
    actions = np.load(actions_path, allow_pickle=False)
    assert actions.shape == (int(row["steps"]), 7) and len(actions) >= 8 and np.isfinite(actions).all()
    executed_sha = hashlib.sha256(actions_path.read_bytes()).hexdigest()
    assert not row.get("executed_action_array_sha256") or executed_sha == row["executed_action_array_sha256"]
    start = (guard["actual"], metadata["init_state_id"], trace["video_seed"], trace["action_seed"])
    return start, checkpoint, expected_success, actions[:8], executed_sha


def read_case_list(source, arm):
    with (ALIGNMENT / source).open(newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if row["case_id"].startswith("clean_")
                and (arm is None or row["arm"] == arm)]
    assert len(rows) == len({row["case_id"] for row in rows}) == 20
    return {row["case_id"]: first_chunk(row) for row in rows}


def rms(array):
    return float(np.sqrt(np.mean(array**2)))


def main():
    groups = {name: read_case_list(*source) for name, source in SOURCES.items()}
    restored = groups["restored784"]
    rows = []
    for name, cases in groups.items():
        assert cases.keys() == restored.keys()
        if name == "restored784":
            continue
        for case_id, (start, checkpoint, success, chunk, sha) in sorted(cases.items()):
            ref_start, ref_checkpoint, ref_success, ref_chunk, ref_sha = restored[case_id]
            assert start == ref_start
            assert (checkpoint == ref_checkpoint) == (name == "learned32")
            delta = chunk - ref_chunk
            rows.append({
                "case_id": case_id, "compared_to_restored784": name,
                "same_checkpoint": checkpoint == ref_checkpoint,
                "success": success, "restored784_success": ref_success,
                "first_action_xyz_rms": rms(delta[0, :3]),
                "first_8_actions_xyz_rms": rms(delta[:, :3]),
                "first_8_actions_rotation_rms": rms(delta[:, 3:6]),
                "first_8_actions_gripper_disagreements": int(np.count_nonzero(delta[:, 6])),
                "first_action_equal": np.array_equal(chunk[0], ref_chunk[0]),
                "executed_action_file_sha256": sha, "restored784_executed_action_file_sha256": ref_sha,
            })
    with (HERE / "first_executed_actions_20261120.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for name in SOURCES:
        comparisons = [row for row in rows if row["compared_to_restored784"] == name]
        if not comparisons:
            continue
        print(name, "clean successes", sum(row["success"] for row in comparisons))
        print("first action differs", sum(not row["first_action_equal"] for row in comparisons))
        for key in ("first_action_xyz_rms", "first_8_actions_xyz_rms", "first_8_actions_rotation_rms"):
            print(key, "median", np.median([row[key] for row in comparisons]))
        print("cases with gripper disagreements",
              sum(row["first_8_actions_gripper_disagreements"] > 0 for row in comparisons))


if __name__ == "__main__":
    main()
