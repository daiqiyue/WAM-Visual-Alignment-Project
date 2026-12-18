"""Compare saved first-block commands and training metrics with the warm 20k baseline."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import median

import numpy as np

from verify_clean_matrix import ALIGNMENT, SOURCES, verify_rollout


COHORT = {"warm784_20k": ("v34/baseline_20000_rollouts.csv", None), **SOURCES}
REFERENCE = "restored784_same_checkpoint"
TRAINING = "v68_interface_audit/validation_and_training_comparison.json"
CASES = {f"clean_t{task:02d}_i{init:02d}" for task in range(10) for init in (7, 8)}


def gather(source, arm):
    episodes = {}
    with source.open(newline="") as stream:
        for row in csv.DictReader(stream):
            case = row["case_id"]
            if case not in CASES or (arm is not None and row["arm"] != arm):
                continue
            assert case not in episodes
            directory = Path(row["metadata"]).parent
            if "checkpoint_sha256" not in row:
                row["checkpoint_sha256"] = json.loads(Path(row["metadata"]).read_text())["checkpoint_sha256"]
            metadata, start, _ = verify_rollout(row)
            actions_file = directory / "actions.npy"
            file_sha = hashlib.sha256(actions_file.read_bytes()).hexdigest()
            assert not row.get("executed_action_array_sha256") or file_sha == row["executed_action_array_sha256"]
            actions = np.load(actions_file, allow_pickle=False)
            assert actions.shape == (metadata["steps"], 7) and np.isfinite(actions).all()
            assert len(actions) >= 8 and np.isin(actions[:, 6], (-1, 1)).all()
            with (directory / "action_trace.jsonl").open() as trace:
                first_plan = json.loads(next(trace))
            planner_commands = actions[:8].copy()
            planner_commands[:, 6] = planner_commands[:, 6] < 0
            assert hashlib.sha256(planner_commands.tobytes()).hexdigest() == first_plan["action_sha256"]
            episodes[case] = (metadata, start, actions[:8].astype(np.float64), file_sha)
    assert episodes.keys() == CASES
    return episodes


def rms(delta):
    return float(np.sqrt(np.mean(np.square(delta))))


def run():
    cohort = {name: gather(ALIGNMENT / source, arm) for name, (source, arm) in COHORT.items()}
    reference = cohort[REFERENCE]
    output = {"completed": True, "paired_cases_per_setting": len(CASES), "reference": REFERENCE,
              "first_block_planner_hashes_matched": len(CASES) * len(cohort), "settings": {}}
    pairs = []
    for name, group in cohort.items():
        scores = []
        for case, (meta, start, actions, file_sha) in sorted(group.items()):
            ref_meta, ref_start, ref_actions, _ = reference[case]
            assert start == ref_start, (name, case)
            if name == "learned32_none":
                assert meta["checkpoint_sha256"] == ref_meta["checkpoint_sha256"]
            delta = actions - ref_actions
            scores.append(dict(case_id=case, setting=name, success=meta["success"], steps=meta["steps"],
                               checkpoint_sha256=meta["checkpoint_sha256"], executed_actions_sha256=file_sha,
                               first_block_translation_rms=rms(delta[:, :3]), first_block_rotation_rms=rms(delta[:, 3:6]),
                               first_block_gripper_disagreements=int(np.count_nonzero(delta[:, 6]))))
        pairs.extend(scores)
        output["settings"][name] = dict(
            clean_successes=sum(row["success"] for row in scores),
            median_first_block_translation_rms=median(row["first_block_translation_rms"] for row in scores),
            median_first_block_rotation_rms=median(row["first_block_rotation_rms"] for row in scores),
            cases_with_first_block_gripper_disagreement=sum(row["first_block_gripper_disagreements"] > 0 for row in scores),
        )
    training = json.loads((ALIGNMENT / TRAINING).read_text())
    assert training["all142_windows_identical"] and training["last1000_training_windows_identical"]
    output["matched_training_and_validation"] = training["models"]
    output["source_sha256"] = {
        source: hashlib.sha256((ALIGNMENT / source).read_bytes()).hexdigest()
        for source in sorted({TRAINING} | {source for source, _ in COHORT.values()})
    }
    return output, pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New report stem for JSON and CSV results")
    args = parser.parse_args()
    output, pairs = run()
    with args.output.with_suffix(".json").open("x") as stream:
        json.dump(output, stream, indent=2)
        stream.write("\n")
    with args.output.with_suffix(".csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(pairs[0]))
        writer.writeheader()
        writer.writerows(pairs)
    print(json.dumps(output["settings"], indent=2))


if __name__ == "__main__":
    main()
