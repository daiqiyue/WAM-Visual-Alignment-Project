"""Read back the first fixed intermediate held-out measurement without loading a model."""

from collections import defaultdict
from hashlib import sha256
from itertools import islice
import json
from pathlib import Path

import numpy as np

from v33.common import digest, now, sha, write


BASE = Path(__file__).resolve().parent / "production"
START = 10000
POINT = 10750


def read(path):
    return json.loads(path.read_text())


def compare(pairs):
    episodes = defaultdict(list)
    for episode, before, after in pairs:
        episodes[episode].append((before, after))
    means = np.array([np.mean(rows, axis=0) for rows in episodes.values()])
    before, after = means.mean(axis=0)
    delta = means[:, 1] - means[:, 0]
    sample = np.random.default_rng(232).integers(0, len(delta), (10000, len(delta)))
    return dict(episodes=len(means), initial=float(before), current=float(after),
                relative_change_percent=float((after / before - 1) * 100),
                paired_delta_95=np.quantile(delta[sample].mean(1), [.025, .975]).tolist())


def run():
    job = (BASE / "training_job.txt").read_text().strip()
    root = BASE / f"GPU_{job}"
    plan_file = BASE / "plan.json"
    start_file = BASE / f"verified_start_{job}.json"
    initial = root / f"validation_{START}.json"
    intermediate = root / f"validation_{POINT}.json"
    plan = read(plan_file)
    assert plan["original_clean_only"]
    assert plan["identity_sha256"] == digest({k: v for k, v in plan.items() if k != "identity_sha256"})
    assert read(start_file)["source_sha256"][str(initial)] == sha(initial)
    a, b = map(read, (initial, intermediate))

    with (root / "updates.jsonl").open() as stream:
        lines = list(islice(stream, POINT - START))
    rows = [json.loads(line) for line in lines]
    assert len(rows) == POINT - START
    for offset, (record, spec) in enumerate(zip(rows, plan["schedule"]), 1):
        assert record["step"] == START + offset and record["key"] == spec["key"]
        assert np.isfinite(record["action"]) and np.isfinite(record["clip"])
        assert record["video"] is None or np.isfinite(record["video"])
        if offset % 4 == 0:
            assert record["weighted_height_gradient"] > 0 and np.isfinite(record["height_loss_metres"])
        else:
            assert record["weighted_height_gradient"] is None
    direct_checks = [r["direct_wrist_tiles"] for r in rows if r["direct_wrist_tiles"] is not None]
    assert direct_checks and min(direct_checks) >= 2

    actions = list(zip(a["action_windows"], b["action_windows"], strict=True))
    assert len(actions) == 142 and all(x["key"] == y["key"] for x, y in actions)
    metrics = {}
    for field in ("mae", "first_four"):
        metrics[field] = compare((int(x["key"].split(":", 1)[0][7:]), x[field], y[field]) for x, y in actions)
        assert metrics[field]["episodes"] == 71

    heights = []
    geometry = list(zip(a["wrist_height"], b["wrist_height"], strict=True))
    assert len(geometry) == 100
    for x, y in geometry:
        assert all(x[k] == y[k] for k in ("window", "target", "geometry", "sign_valid"))
        target = np.array(x["target"])
        old, new = (np.abs(np.array(r["prediction"]) - target) for r in (x, y))
        heights.extend((x["window"]["episode_index"], i, j) for i, j in zip(old, new, strict=True))
    assert len(heights) == 1317
    metrics["height_metres"] = compare(heights)
    assert metrics["height_metres"]["episodes"] == 50
    output = BASE / f"verified_clean_{POINT}.json"
    result = dict(utc=now(), job=job, step=POINT, new_updates=len(rows),
                  auxiliary_updates=sum(r["weighted_height_gradient"] is not None for r in rows),
                  direct_tile_checks=direct_checks, original_clean_only=True, scored_rollouts=0,
                  scope="held-out original clean demonstrations; no matched native measurement at this step",
                  metrics=metrics, raw_updates_prefix_sha256=sha256("".join(lines).encode()).hexdigest(),
                  sources={str(p): sha(p) for p in (plan_file, start_file, initial, intermediate, Path(__file__).resolve())})
    if not output.exists():
        write(output, result)
    assert read(output)["metrics"] == metrics
    print(output, metrics, flush=True)


if __name__ == "__main__":
    run()
