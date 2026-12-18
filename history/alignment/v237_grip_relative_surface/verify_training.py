"""Read the actual v237 training stream, fixed validation, and checkpoint receipts."""

from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from v33.common import ROOT, digest, now, sha, write
from v232_wrist_height_policy.verify_intermediate import compare, read


BASE = Path(__file__).resolve().parent
OUT = BASE / "production"
START = 10000
NATIVE = ROOT / "alignment/v216_contact_direct/production/GPU_7214347_matched_native"


def geometry(before, after):
    pairs = []
    for start, end in zip(before["grip_surface"], after["grip_surface"], strict=True):
        assert start["window"] == end["window"] and start["window"]["split"] == "validation"
        ep = start["window"]["episode_index"]
        pairs.extend((ep, a, b) for a, b in zip(start["error_metres"], end["error_metres"], strict=True))
    assert len(pairs) == 1063 and len({r[0] for r in pairs}) == 62
    return compare(pairs)


def action(before, after):
    aligned = list(zip(before["action_windows"], after["action_windows"], strict=True))
    assert len(aligned) == 142 and all(a["key"] == b["key"] for a, b in aligned)
    return {metric: compare((int(a["key"].split(":",1)[0][7:]), a[metric], b[metric]) for a,b in aligned)
            for metric in ("mae", "first_four")}


def run(point):
    submission = read(OUT / "submission.json")
    root = OUT / f"GPU_{submission['training_job']}"
    plan_file = OUT / "plan.json"
    p = read(plan_file)
    assert p["identity_sha256"] == submission["identity_sha256"] == digest({k:v for k,v in p.items() if k != "identity_sha256"})
    assert p["original_clean_only"] and all(sha(path) == h for path,h in p["sources"].items())
    initial, calibration_path = (root / part for part in ("validation_10000.json", "calibration.json"))
    anchor = read(initial)
    assert anchor["action_windows"] == read(NATIVE / "initial.json")["action_windows"]
    qualification = BASE / "verified_readout.json"
    frozen_error = read(qualification)["metrics"]["all"]["mean_3d_distance_m"]["visual"]
    assert abs(anchor["grip_surface_m"]-frozen_error) < .00002
    cal = read(calibration_path)
    assert cal["original_clean_train_only"] and cal["estimated_on_actual_10k_anchor"]
    assert [r["window"] for r in cal["examples"]] == [p["training_labels"][i]["window"] for i in p["calibration"]]
    ratios = np.array([r["ratio"] for r in cal["examples"]])
    assert len(ratios) == 30 and np.isfinite(ratios).all() and (ratios > 0).all()
    coefficient = cal["coefficient"]
    source = root / "updates.jsonl"
    lines = [line for line in source.read_bytes().splitlines(keepends=True) if line.endswith(b"\n")]
    if point is not None:
        assert len(lines) >= point - START
        lines = lines[:point - START]
    updates = [json.loads(line) for line in lines]
    assert len(updates) >= 4 and len(updates) <= len(p["schedule"])
    for row, spec in zip(updates, p["schedule"]):
        assert (row["step"], row["key"]) == (spec["index"]+1, spec["key"])
        assert np.isfinite(row["action"]) and np.isfinite(row["clip"])
        assert row["video"] is None or np.isfinite(row["video"])
        if spec["wrist"] is None:
            assert row["depth"] is None and row["weighted_depth_gradient"] is None
        else:
            assert np.isfinite(row["depth"]) and row["weighted_depth_gradient"] > 0
    with (NATIVE / "updates.jsonl").open() as f:
        reference = [json.loads(next(f)) for _ in range(3)]
    assert all(all(x[k] == y[k] for k in ("step","key","action","video")) for x,y in zip(updates, reference))
    first = updates[3]
    assert first["step"] == 10004 and first["direct_wrist_tiles"] > 0
    files = [plan_file, initial, calibration_path, qualification, NATIVE/"initial.json"]
    metrics = {}
    if point is not None:
        current = root / f"validation_{point}.json"
        result = read(current)
        files.append(current)
        metrics.update(against_start=action(anchor, result), grip_surface=geometry(anchor, result))
        control = NATIVE / f"validation_{point}.json"
        if control.exists():
            metrics["against_equal_budget_native"] = action(read(control),result)
            files.append(control)
        if point == 12500:
            receipt_file = root / "checkpoint_12500_receipt.json"
            receipt = read(receipt_file)
            assert receipt["exact_training_resume_available"] and sha(receipt["path"]) == receipt["sha256"]
            files.append(receipt_file)
        if point == 15000:
            report = root / "completed.json"
            done = read(report)
            assert done["point"]["full_restore_exact"] and done["new_updates"] == 5000 and done["coverage"]["unique_episodes"] == 308
            assert sha(source) == done["updates_sha256"] and sha(current) == done["point"]["validation_sha256"]
            files.append(report)
    report = dict(utc=now(), job=submission["training_job"], status="verified_updates", original_clean_only=True,
                  matched_initial_windows=len(anchor["action_windows"]), matched_initial_ordinary_updates=3,
                  verified_updates=len(updates), auxiliary_updates=sum(r["depth"] is not None for r in updates),
                  updates_prefix_sha256=sha256(b"".join(lines)).hexdigest(),
                  coefficient=coefficient, calibrated_gradient_ratio_median=float(np.median(ratios) * coefficient),
                  calibrated_gradient_ratio_p95=float(np.quantile(ratios,.95) * coefficient),
                  first_auxiliary=first, initial_grip_surface_error_metres=anchor["grip_surface_m"], metrics=metrics,
                  sources={str(path):sha(path) for path in files}, closedloop_scored=False)
    out = OUT / (f"verified_clean_{point}.json" if point else f"verified_start_{len(updates)}.json")
    if not out.exists():
        write(out, report)
    print(out, len(updates), report["auxiliary_updates"], coefficient, first["weighted_depth_gradient"], flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--point", type=int, choices=(10750,12500,15000))
    run(p.parse_args().point)
