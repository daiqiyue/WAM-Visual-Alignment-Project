"""Independently pair the fixed geometry training midpoint to the same-budget native model."""

from hashlib import sha256
from itertools import islice
import json
from pathlib import Path

import numpy as np

from v33.common import digest, now, sha, write
from v232_wrist_height_policy.verify_intermediate import compare, read


ROOT = Path(__file__).resolve().parents[1]
NATIVE = ROOT / "v216_contact_direct" / "production"
BRANCHES = {"depth": "v229_wrist_depth_policy", "height": "v232_wrist_height_policy"}
START, MIDPOINT = 10000, 12500


def action_rows(a, b, metric):
    windows = list(zip(a["action_windows"], b["action_windows"], strict=True))
    assert len(windows) == 142 and all(x["key"] == y["key"] for x, y in windows)
    return ((int(x["key"].split(":", 1)[0][7:]), x[metric], y[metric]) for x, y in windows)


def verify(name, job=None, validation_only=False):
    base = ROOT / BRANCHES[name] / "production"
    job = job or (base / "training_job.txt").read_text().strip()
    run = base / f"GPU_{job}"
    index = "wrist_depth" if name == "depth" else "wrist_height"
    grad = "weighted_depth_gradient" if name == "depth" else "weighted_height_gradient"
    native_plan, plan_path = NATIVE / "plan.json", base / "plan.json"
    p, native = read(plan_path), read(native_plan)
    assert p["original_clean_only"]
    for plan in (p, native):
        assert plan["identity_sha256"] == digest({k: v for k, v in plan.items() if k != "identity_sha256"})
    assert p["validation_indices"] == native["validation_indices"]
    assert p["checkpoint"]["receipt"]["sha256"] == native["parent_10k"]
    n_run = NATIVE / "GPU_7214347_matched_native"
    initial, candidate = (run / f"validation_{point}.json" for point in (START, MIDPOINT))
    control_initial, control = n_run / "initial.json", n_run / f"validation_{MIDPOINT}.json"
    receipt = run / f"checkpoint_{MIDPOINT}_receipt.json"
    if not candidate.is_file() or (not validation_only and not receipt.is_file()):
        print(name, "waiting for fixed midpoint", flush=True)
        return False
    before, after, ref = map(read, (initial, candidate, control))
    assert before["action_windows"] == read(control_initial)["action_windows"]
    sources = [plan_path, native_plan, initial, candidate, control_initial, control, Path(__file__).resolve()]
    if not validation_only:
        receipt_record = read(receipt)
        assert sha(receipt_record["path"]) == receipt_record["sha256"]
        sources.append(receipt)

    trace = run / "updates.jsonl"
    with trace.open() as f:
        lines = list(islice(f, MIDPOINT - START))
    assert len(lines) == MIDPOINT - START
    updates = [json.loads(line) for line in lines]
    for number, (u, spec) in enumerate(zip(updates, p["schedule"]), 1):
        assert u["step"] == START + number and u["key"] == spec["key"]
        assert (spec["wrist"] is not None) == (number % 4 == 0)
        assert (u[grad] is not None and u[grad] > 0) if spec["wrist"] is not None else u[grad] is None

    metrics = {field: dict(versus_initial=compare(action_rows(before, after, field)),
                           versus_matched_native=compare(action_rows(ref, after, field))) for field in ("mae", "first_four")}
    assert all(item["episodes"] == 71 for value in metrics.values() for item in value.values())
    geometry = []
    for x, y in zip(before[index], after[index], strict=True):
        assert all(x[k] == y[k] for k in ("window", "target", "geometry", "sign_valid"))
        labels = np.asarray(x["target"])
        old, new = (np.abs(np.asarray(r["prediction"]) - labels) for r in (x, y))
        geometry.extend((x["window"]["episode_index"], i, j) for i, j in zip(old, new, strict=True))
    metrics[index] = compare(geometry)
    assert metrics[index]["episodes"] == 50
    suffix = f"_validation_only_{job}" if validation_only else ""
    evidence = base / f"verified_clean_{MIDPOINT}_matched{suffix}.json"
    result = dict(utc=now(), job=job, new_updates=len(updates), step=MIDPOINT, original_clean_only=True,
                  auxiliary_updates=sum(u[grad] is not None for u in updates), metrics=metrics,
                  scored_rollouts=0, checkpoint_verified=not validation_only,
                  parent_checkpoint=native["parent_10k"],
                  updates_prefix_sha256=sha256("".join(lines).encode()).hexdigest(),
                  source_sha256={str(s): sha(s) for s in sources})
    if not evidence.exists():
        write(evidence, result)
    assert read(evidence)["metrics"] == metrics
    print(evidence, metrics, flush=True)
    return True


if __name__ == "__main__":
    from argparse import ArgumentParser

    cli = ArgumentParser(description=__doc__)
    cli.add_argument("branch", choices=BRANCHES)
    cli.add_argument("--job")
    cli.add_argument("--validation-only", action="store_true")
    args = cli.parse_args()
    verify(args.branch, args.job, args.validation_only)
