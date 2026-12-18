"""Verify completed clean cases against saved simulator starts and action logs."""

import csv
import hashlib
import json
from pathlib import Path
from statistics import median


HERE = Path(__file__).resolve().parent
ALIGNMENT = HERE.parent
LEARNED = "v67_arps/results/rollouts.csv"
NATIVE = "v100_native_relation_evaluation/full_results/rollouts.csv"
SOURCES = {
    "learned32_none": (LEARNED, "none"),
    "learned32_current": (LEARNED, "current"),
    "learned32_future": (LEARNED, "future"),
    "restored784_same_checkpoint": ("v69_native_regression/paired_clean_results.csv", None),
    "native784_5k_none": (NATIVE, "none"),
    "native784_5k_current": (NATIVE, "current"),
    "native784_5k_future": (NATIVE, "future"),
    "scratch_multilayer_20k": ("v112_fresh_head_evaluation/clean_results/rollouts.csv", "fresh_head"),
}


def read_json(path):
    return json.loads(path.read_text())


def verify_rollout(row):
    metadata_path = Path(row["metadata"])
    directory = metadata_path.parent
    metadata = read_json(metadata_path)
    success = bool(int(row.get("success", row.get("native_restored_success"))))
    steps = int(row["steps"])
    assert metadata["case_id"] == row["case_id"]
    assert metadata["task_index"] == int(row["task_index"])
    assert metadata["checkpoint_sha256"] == row["checkpoint_sha256"]
    assert metadata["success"] is success and metadata["steps"] == steps
    assert metadata["status"] == "completed" and not metadata["exceptions"]
    assert metadata["replan_steps"] == 8 and metadata["reset_and_all_chunk_seeds_verified"]
    assert metadata["termination_reason"] == ("simulator_success" if success else "520_step_limit")
    assert success or steps == 520
    start = read_json(directory / "canonical_start_guard.json")
    assert start["passed"] and start["actual"]["post_warmup_simulator_state_sha256"]
    reset = read_json(directory / "reset.json")
    for field in ("counter", "action_chunk_index", "reference_cache_entries_after"):
        assert reset[field] == 0
    with (directory / "action_trace.jsonl").open() as stream:
        trace = [json.loads(line) for line in stream]
    assert len(trace) == (steps + 7) // 8
    seed = reset["RNG_seed"]
    for index, chunk in enumerate(trace):
        assert chunk["chunk"] == chunk["counter_before"] == index
        assert chunk["shape"] == [8, 7] and chunk["all_finite"]
        assert chunk["video_seed"] == seed + index and chunk["action_seed"] == seed + index + 1
    start_identity = (start["actual"], metadata["init_state_id"], metadata["instruction"], seed)
    return metadata, start_identity, len(trace)


def main():
    results = {}
    starts = {}
    source_hashes = {}
    for label, (relative_path, arm) in SOURCES.items():
        source = ALIGNMENT / relative_path
        source_hashes[relative_path] = hashlib.sha256(source.read_bytes()).hexdigest()
        outcomes = results[label] = {}
        with source.open(newline="") as stream:
            for row in csv.DictReader(stream):
                case = row["case_id"]
                if not case.startswith("clean_") or (arm is not None and row["arm"] != arm):
                    continue
                metadata, start, chunks = verify_rollout(row)
                assert case not in outcomes
                assert starts.setdefault(case, start) == start, (label, case)
                outcomes[case] = {
                    "success": int(metadata["success"]), "steps": metadata["steps"],
                    "chunks": chunks, "checkpoint_sha256": metadata["checkpoint_sha256"],
                }
        assert len(outcomes) == 20
    cases = sorted(f"clean_t{task:02d}_i{init:02d}" for task in range(10) for init in (7, 8))
    assert all(set(outcomes) == set(cases) for outcomes in results.values())
    for case in cases:
        assert results["learned32_none"][case]["checkpoint_sha256"] == (
            results["restored784_same_checkpoint"][case]["checkpoint_sha256"]
        )

    report = {
        "source_sha256": source_hashes,
        "total_completed_rollouts": len(results) * len(cases),
        "total_action_chunks_checked": sum(row["chunks"] for group in results.values() for row in group.values()),
        "learned32_all_three_failed": [
            case for case in cases if not any(results[label][case]["success"] for label in SOURCES if label.startswith("learned32_"))
        ],
        "variants": {},
    }
    with (HERE / "clean_matrix_verified_20261120.csv").open("w", newline="") as stream:
        columns = ["case_id", "variant", "success", "executed_steps", "action_chunks", "checkpoint_sha256"]
        writer = csv.writer(stream)
        writer.writerow(columns)
        for label, outcomes in results.items():
            for case in cases:
                row = outcomes[case]
                writer.writerow([case, label, row["success"], row["steps"], row["chunks"], row["checkpoint_sha256"]])
            solved = [row["steps"] for row in outcomes.values() if row["success"]]
            report["variants"][label] = {
                "successes": len(solved), "completed": len(cases),
                "median_steps_for_successes_only": median(solved),
                "timeouts": [case for case, row in outcomes.items() if not row["success"]],
            }
    serialized = json.dumps(report, indent=2) + "\n"
    (HERE / "clean_matrix_verified_20261120.json").write_text(serialized)
    print(serialized, end="")


if __name__ == "__main__":
    main()
