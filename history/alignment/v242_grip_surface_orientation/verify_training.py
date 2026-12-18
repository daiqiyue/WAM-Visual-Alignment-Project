"""Audit the real training prefix and pair fixed clean validation measurements."""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path

import numpy as np

from v33.common import now, sha, write
from v216_contact_direct.live_readback import json_lines
from v232_wrist_height_policy.verify_intermediate import compare, read
from v237_grip_relative_surface.verify_training import NATIVE, action
from v242_grip_surface_orientation import production


def orientations(start, later):
    pooled = []
    for a,b in zip(start["surface_orientation"], later["surface_orientation"], strict=True):
        window = a["window"]
        assert window == b["window"] and window["split"] == "validation"
        pooled.extend((window["episode_index"], x,y)
                      for x,y in zip(a["angular_error_degrees"], b["angular_error_degrees"], strict=True))
    assert len(pooled) == 679 and len({row[0] for row in pooled}) == 59
    return compare(pooled)


def run(point):
    plan = production.checked()
    submission = read(production.OUT/"submission.json")
    assert submission["identity_sha256"] == plan["identity_sha256"]
    root = production.OUT/f"GPU_{submission['training_job']}"
    initial = root/"validation_10000.json"
    baseline = read(initial)
    assert baseline["action_windows"] == read(NATIVE/"initial.json")["action_windows"]
    assert abs(baseline["orientation_degrees"] - plan["expected_anchor_angle"]) <= .03
    calibration = root/"calibration.json"
    c = read(calibration)
    assert c["original_clean_train_only"] and c["estimated_on_actual_10k_anchor"]
    assert [r["window"] for r in c["examples"]] == [plan["training_labels"][i]["window"] for i in plan["calibration"]]
    ratios = np.asarray([r["ratio"] for r in c["examples"]])
    effective = ratios*c["coefficient"]
    assert len(effective) == 30 and np.isfinite(effective).all() and (effective > 0).all()
    assert np.median(effective) <= .100001 and np.quantile(effective,.95) <= .300001
    source = root/"updates.jsonl"
    cutoff = point-10000 if point else 4
    lines = [line for line in source.read_bytes().splitlines(keepends=True) if line.endswith(b"\n")][:cutoff]
    updates = json_lines(source)[:cutoff]
    assert len(lines) == len(updates) == cutoff
    for row,spec in zip(updates,plan["schedule"]):
        assert (row["step"], row["key"]) == (spec["index"]+1,spec["key"])
        assert np.isfinite(row["action"]) and np.isfinite(row["clip"])
        if spec["wrist"] is None:
            assert row["weighted_depth_gradient"] is None and row["depth"] is None
        else:
            assert np.isfinite(row["depth"]) and row["weighted_depth_gradient"] > 0
    assert updates[3]["direct_wrist_tiles"] > 0
    control = json_lines(NATIVE/"updates.jsonl")[:3]
    assert all(all(x[k] == y[k] for k in ("step","key","video","action")) for x,y in zip(updates,control))
    metrics, files = {}, [initial, calibration, production.PLAN, Path(__file__)]
    if point:
        target = root/f"validation_{point}.json"
        later = read(target)
        metrics = dict(against_start=action(baseline,later), orientation_degrees=orientations(baseline,later))
        native = NATIVE/f"validation_{point}.json"
        if native.exists():
            metrics["against_matched_native"] = action(read(native),later)
            files.append(native)
        files.append(target)
    if point in (12500, 15000):
        receipt = root/("checkpoint_12500_receipt.json" if point == 12500 else "completed.json")
        evidence = read(receipt)
        if point == 15000:
            assert evidence["coverage"]["unique_episodes"] == 308 and evidence["new_updates"] == 5000
            assert sha(source) == evidence["updates_sha256"] and evidence["point"]["full_restore_exact"]
            assert sha(target) == evidence["point"]["validation_sha256"]
            evidence = evidence["point"]["receipt"]
        assert evidence["exact_training_resume_available"] and sha(evidence["path"]) == evidence["sha256"]
        files.append(receipt)
    output = production.OUT/f"verified_{point or 'start_4'}.json"
    result = dict(utc=now(), status="verified_training", job=submission["training_job"], original_clean_only=True,
                  first_three_ordinary_updates_exact=True, first_auxiliary=updates[3], verified_updates=cutoff,
                  verified_auxiliary=sum(r["depth"] is not None for r in updates), metrics=metrics,
                  raw_prefix_sha256=sha256(b"".join(lines)).hexdigest(),
                  effective_gradient_ratio_median=float(np.median(effective)),
                  effective_gradient_ratio_p95=float(np.quantile(effective,.95)),
                  sources={str(p):sha(p) for p in files})
    if not output.exists():
        write(output,result)
    else:
        assert read(output)["raw_prefix_sha256"] == result["raw_prefix_sha256"]
    print(output, cutoff, result["verified_auxiliary"], metrics, flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--point", type=int, choices=(10750,12500,15000))
    run(parser.parse_args().point)
