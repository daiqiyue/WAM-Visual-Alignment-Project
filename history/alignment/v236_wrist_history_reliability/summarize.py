"""Verify and summarize action sensitivity by held-out expert demonstration."""

from collections import defaultdict
import numpy as np

from v33.common import now, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from .probe import ARMS, BASE, CHANGES, MOTION_THRESHOLD_M, PLAN, history


def paired(rows, metric, control, changed):
    by_episode = defaultdict(list)
    for row in rows:
        by_episode[row["episode"]].append((metric(row["scopes"][control]), metric(row["scopes"][changed])))
    if not by_episode:
        return dict(episodes=0, windows=0, measured=False)
    data = np.array([np.mean(x, axis=0) for x in by_episode.values()])
    a, b = data.mean(axis=0)
    delta = data[:, 1] - data[:, 0]
    rng = np.random.default_rng(236)
    draws = rng.integers(0, len(delta), (10000, len(delta)))
    confidence = np.quantile(delta[draws].mean(axis=1), [.025, .975])
    return dict(episodes=len(by_episode), windows=len(rows), reference=float(a), candidate=float(b),
                relative_change_pct=float(100 * (b / a - 1)) if a else None, paired_delta95=confidence.tolist())


def score(rows):
    output = {}
    for control in ARMS[:2]:
        output[control] = {}
        for i, part in enumerate(("full", "first_four")):
            entry = output[control][part] = {
                name: paired(rows, lambda arm: arm[name]["distance"][i], control, "transported") for name in CHANGES
            }
            entry["canonical_expert_mae"] = paired(rows, lambda arm: arm["canonical_error"][i], control, "transported")
            entry["joint_expert_mae"] = paired(rows, lambda arm: arm["observed_both"]["error"][i], control, "transported")
    return output


def run():
    read = history.read
    receipt_file = BASE / "submission.json"
    receipt = read(receipt_file)
    plan = read(PLAN)
    job = receipt["job"]
    slurm_done(job)
    raw_file = BASE / f"GPU_{job}" / "completed.json"
    raw = read(raw_file)
    assert raw["job"] == job and raw["plan"] == receipt["plan"] == plan["identity_sha256"]
    assert raw["original_clean_only"] and raw["no_future_rgb"] and raw["updates"] == raw["rollouts"] == raw["shared_writes"] == 0
    baseline_file = plan["v234_action_replay"]
    baseline = read(baseline_file)
    rows = raw["rows"]
    assert len(rows) == 142 and len({row["episode"] for row in rows}) == 71
    for row, old in zip(rows, baseline["rows"], strict=True):
        assert row["key"] == old["key"] and row["tiles"] == old["cells"]
        for name in ARMS:
            arm = row["scopes"][name]
            assert arm["canonical_error"] == old["scores"][name]
            for change in CHANGES:
                assert np.isfinite([*arm[change]["distance"], *arm[change]["error"]]).all()
            if name == "native":
                assert arm["observed_past"]["distance"] == [0, 0]
                assert arm["observed_current"] == arm["observed_both"]
        if not row["tiles"]:
            assert row["motion_metres"] is None
            assert row["scopes"]["same_index"] == row["scopes"]["transported"] == row["scopes"]["native"]
    active = [row for row in rows if row["tiles"]]
    moving = [row for row in active if row["motion_metres"] >= MOTION_THRESHOLD_M]
    stationary = [row for row in active if row["motion_metres"] < MOTION_THRESHOLD_M]
    scores = {name: score(values) for name, values in (
        ("all", rows), ("active", active), ("active_moving", moving), ("active_less_motion", stationary))}
    counts = {name: len(values) for name, values in (("all", rows), ("active", active), ("active_moving", moving), ("active_less_motion", stationary))}
    output = BASE / "verified.json"
    paths = (PLAN, receipt_file, raw_file, baseline_file)
    if not output.exists():
        write(output, dict(utc=now(), job=job, untouched_original_clean_rgb=True, new_updates=0, new_rollouts=0,
                          counts=counts, scores=scores, sources={str(p): sha(p) for p in paths}))
    print(output, counts, scores["all"]["native"]["full"], flush=True)


if __name__ == "__main__":
    run()
