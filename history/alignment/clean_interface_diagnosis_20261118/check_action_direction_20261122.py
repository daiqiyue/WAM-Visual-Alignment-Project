"""Recheck the paired clean starts, archived action route and first commands."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import median

import numpy as np

from compare_warm_baseline import CASES, COHORT, REFERENCE, gather
from verify_clean_matrix import ALIGNMENT


SETTINGS = (
    "warm784_20k",
    "learned32_none",
    "learned32_current",
    "learned32_future",
    REFERENCE,
    "scratch_multilayer_20k",
)
SHARED_SOURCES = (
    "alignment/v3/evaluate.py",
    "alignment/v34/evaluate.py",
    "alignment/v34/evaluate_repair.py",
    "alignment/v67_arps/runtime.py",
    "alignment/v66_arps/state.py",
    "alignment/src/runtime.py",
    "alignment/v3/runtime.py",
)


def archived_sources():
    runs = (
        ("v67_arps", "none", 7, "v67_arps/evaluate.py"),
        ("v69_native_regression", "native_restore", 4, "v69_native_regression/inference.py"),
    )
    verified = {}
    for run, arm, shard_count, entrypoint in runs:
        experiment = ALIGNMENT / run
        plan = json.loads((experiment / "evaluation_plan.json").read_text())
        sources = (*SHARED_SOURCES, f"alignment/{entrypoint}")
        for shard in range(shard_count):
            snapshot = experiment / "evaluation" / arm / f"shard{shard}" / "source_snapshot"
            for source in sources:
                digest = hashlib.sha256((snapshot / source).read_bytes()).hexdigest()
                assert digest == plan["sources"][source], (run, shard, source)
                if source in SHARED_SOURCES:
                    assert verified.setdefault(source, digest) == digest, source
    return verified, sum(shards * (len(SHARED_SOURCES) + 1) for _, _, shards, _ in runs)


def translation_comparison(actions, reference):
    actual = actions[:, :3].ravel()
    expected = reference[:, :3].ravel()
    norms = np.linalg.norm(actual), np.linalg.norm(expected)
    assert min(norms) > 0
    dot = float(actual @ expected)
    fitted_scale = max(0.0, dot / float(expected @ expected))
    difference = np.linalg.norm(actual - expected)
    remaining = np.linalg.norm(actual - fitted_scale * expected)
    return {
        "xyz_block_cosine": dot / float(norms[0] * norms[1]),
        "best_nonnegative_reference_scale": fitted_scale,
        "remaining_fraction_of_xyz_difference_energy": float((remaining / difference) ** 2)
        if difference > 0 else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New JSON and CSV output stem")
    args = parser.parse_args()
    shared, checks = archived_sources()
    groups = {
        setting: gather(ALIGNMENT / COHORT[setting][0], COHORT[setting][1])
        for setting in SETTINGS
    }
    rows = []
    summary = {}
    for setting, group in groups.items():
        settings_rows = []
        for case in sorted(CASES):
            meta, start, actions, file_sha = group[case]
            target, target_start, reference, _ = groups[REFERENCE][case]
            assert start == target_start
            if setting == "learned32_none":
                assert meta["checkpoint_sha256"] == target["checkpoint_sha256"]
            record = dict(
                setting=setting, case_id=case, task_index=meta["task_index"],
                success=meta["success"], steps=meta["steps"],
                checkpoint_sha256=meta["checkpoint_sha256"], action_file_sha256=file_sha,
                first_eight_gripper_commands_equal=bool(np.array_equal(actions[:, 6], reference[:, 6])),
                **translation_comparison(actions, reference),
            )
            settings_rows.append(record)
        rows.extend(settings_rows)
        fractions = [row["remaining_fraction_of_xyz_difference_energy"] for row in settings_rows
                     if row["remaining_fraction_of_xyz_difference_energy"] is not None]
        successes = [row for row in settings_rows if row["success"]]
        summary[setting] = dict(
            successes=len(successes), total=len(settings_rows),
            timeouts=sum(row["steps"] == 520 and not row["success"] for row in settings_rows),
            success_median_steps=median(row["steps"] for row in successes),
            first_eight_gripper_command_matches=sum(row["first_eight_gripper_commands_equal"] for row in settings_rows),
            median_xyz_block_cosine=median(row["xyz_block_cosine"] for row in settings_rows),
            median_remaining_fraction_of_xyz_difference_energy=median(fractions) if fractions else None,
            success_per_task={t: sum(r["success"] for r in settings_rows if r["task_index"] == t) for t in range(10)},
        )
    out = dict(
        reference=REFERENCE, start_and_first_planner_hash_checks=len(rows),
        archived_source_checks=checks, shared_source_sha256=shared, settings=summary,
        metric_scope="First eight XYZ commands computed from the common start. A fitted scalar is descriptive, never applied to the policy.",
        new_training_updates=0, new_rollouts=0,
    )
    with args.output.with_suffix(".csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with args.output.with_suffix(".json").open("x") as stream:
        json.dump(out, stream, indent=2)
        stream.write("\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
