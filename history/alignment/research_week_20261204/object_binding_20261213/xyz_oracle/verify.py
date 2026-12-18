"""Summarize the locked mug release comparison and verify intervention commands."""
from argparse import ArgumentParser
from collections import Counter
import csv
import json
from math import dist, isclose
from pathlib import Path

from run import ARMS, ARCHIVED_DIAGNOSTIC, CUP, filehash
from original_release import GAIN, INSERT, VELOCITY

import tarfile

HERE = Path(__file__).resolve().parent


def compare_commands(trial):
    for condition, arm in trial["arms"].items():
        insertions = arm["insertions"]
        assert len(insertions) <= INSERT
        if condition == "original_tape":
            assert not insertions
            continue
        prior = arm["prefix"]["start"]
        for step in insertions:
            command = step["command"]
            assert command[3:6] == [0, 0, 0] and command[6] > 0
            gain_xy = [GAIN * entry / 100 for entry in prior["delta_cm"][:2]]
            norm = dist(gain_xy, [0, 0])
            xy = [v * min(1, VELOCITY / max(norm, 1e-10)) for v in gain_xy]
            if step["lost"] or condition == "matched_pause":
                xy = [0, 0]
            for actual, expected in zip(command[:2], xy):
                assert isclose(actual, expected, abs_tol=1e-7)
            expected_z = 0
            if condition == "xyz_lower" and not step["lost"]:
                available = (max(0, VELOCITY**2 - sum(v*v for v in command[:2])))**.5
                expected_z = max(-min(.2, available), min(0, GAIN*(prior["delta_cm"][2]/100+.01)))
            assert isclose(command[2], expected_z, abs_tol=1e-7)
            prior = step


def run(job, out):
    lock = HERE / "lock.json"
    with tarfile.open(ARCHIVED_DIAGNOSTIC) as a:
        reference = json.load(a.extractfile("verified.json"))["rows"]
    scalars = ["success", "target_terminal", "detached_on_17_through_24"]
    by_case = []
    for i, case in enumerate(CUP):
        filename = HERE / f"result-{job}_{i}.json"
        record = json.loads(filename.read_text())
        assert record["case"] == case and record["lock"] == filehash(lock)
        assert record["raw_start"] == reference[case]["raw_start"]
        for condition in ARMS[:3]:
            arm = record["arms"][condition]
            previous = reference[case]["arms"][condition]
            assert arm["commands_sha256"] == previous["commands_sha256"]
            assert arm["success"] == previous["success"]
            assert arm["target_terminal"] == previous["target_terminal"]
        compare_commands(record)
        row = dict(case=case, category=record["category"], raw_start=record["raw_start"],
                   source=filename.name, source_sha256=filehash(filename))
        for condition, arm in record["arms"].items():
            scalars_for_arm = {key: arm[key] for key in scalars}
            scalars_for_arm.update(
                steps=arm["steps"], reason=arm["reason"],
                release_xy_cm=arm["release"]["xy_cm"] if arm["release"] else None,
                release_mug_above_plate_cm=-arm["release"]["delta_cm"][2] if arm["release"] else None,
                nonzero_z=sum(s["command"][2] < -1e-6 for s in arm["insertions"]))
            row.update({f"{condition}.{key}": value for key, value in scalars_for_arm.items()})
        by_case.append(row)

    comparison = {}
    for metric in scalars:
        reference_key, intervention_key = f"horizontal_center.{metric}", f"xyz_lower.{metric}"
        gains = [r for r in by_case if r[reference_key] is False and r[intervention_key] is True]
        losses = [r for r in by_case if r[reference_key] is True and r[intervention_key] is False]
        comparison[metric] = dict(gains=[r["case"] for r in gains],
                                  losses=[r["case"] for r in losses],
                                  raw_gains=len({r["raw_start"] for r in gains}),
                                  raw_losses=len({r["raw_start"] for r in losses}))
    summary = {}
    for condition in ARMS:
        summary[condition] = {metric: dict(Counter(str(row[f"{condition}.{metric}"]) for row in by_case))
                              for metric in scalars}
    passed = comparison["success"]["raw_gains"] >= 2 and all(
        not comparison[metric]["losses"] for metric in ("success", "detached_on_17_through_24"))
    report = dict(total=len(by_case), physical_starts=len({row["raw_start"] for row in by_case}),
                  summaries=summary, xyz_vs_xy=comparison, gate_passed=passed, job=job,
                  seal_sha256=filehash(lock), replay_rows=by_case)
    with (out / "verified.json").open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    with (out / "per_case.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=by_case[0].keys())
        writer.writeheader()
        writer.writerows(by_case)
    print(json.dumps({k: v for k, v in report.items() if k != "replay_rows"}, indent=2))


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--job", type=int, required=True)
    parser.add_argument("--out", type=Path, default=HERE)
    options = parser.parse_args()
    run(options.job, options.out)
