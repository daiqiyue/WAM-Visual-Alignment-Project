"""Paired clean calibration contrasts for independently restored contact scores."""

from argparse import ArgumentParser
from collections import defaultdict

import numpy as np

from continue_native import filehash, write
from gate import ASSETS
from grasp_fit import ARMS, DATA
from restart_registry import read


def contrast(rows, delta):
    per_task = defaultdict(lambda: defaultdict(list))
    for row, difference in zip(rows, delta, strict=True):
        per_task[row["task"]][row["episode"]].append(float(difference))
    samples = [np.asarray([np.mean(window) for window in episodes.values()]) for episodes in per_task.values()]
    rng = np.random.default_rng(20261214)
    replicates = np.concatenate([rng.choice(task, (10000, len(task)), replace=True) for task in samples], axis=1)
    return dict(brier_difference=float(np.mean(np.concatenate(samples))),
                episode_paired_interval=np.quantile(replicates.mean(axis=1), [.025, .975]).tolist())


def run(job, out):
    home = ASSETS / f"preopening_role_contact_{job}"
    receipt = read(home / "verified.json")
    assert read(home / "independent.json")["parent"] == filehash(home / "verified.json")
    assert receipt["support"] == filehash(DATA) and receipt["predictions"] == filehash(home / "predictions.npz")
    support = read(DATA)
    selected = np.asarray([r["split"] == "validation" and r["near_opening"] for r in support["rows"]])
    rows = [r for r, keep in zip(support["rows"], selected, strict=True) if keep]
    labels = np.asarray([r["held"] for r in rows])
    with np.load(home / "predictions.npz", allow_pickle=False) as predictions:
        losses = {arm: (predictions[arm].mean(axis=0)[selected] - labels)**2 for arm in ARMS}
    results = {f"{arm}_vs_pose": contrast(rows, losses[arm] - losses["pose"]) for arm in ARMS if arm != "pose"}
    results["both_vs_vision"] = contrast(rows, losses["both"] - losses["vision"])
    result = dict(closed_validation_result=receipt["metrics"], preopening_paired=results, episodes=len({r["episode"] for r in rows}),
                  rows=len(rows), protected_cases_read=0, source=filehash(home / "verified.json"))
    write(out, result)
    print(results, flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("job")
    p.add_argument("out")
    args = p.parse_args()
    run(args.job, args.out)
