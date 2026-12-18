"""Quantify paired task-level variation in the frozen clean goal readout."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path

import numpy as np

from ..camera_geometry_gate.qualify import read, sha, write

ARMS = ("proprio_time", "fixed_image_grid", "receiver_aligned")
METRICS = ("balanced_accuracy", "partial_exact", "false_complete")


def summarize_task(rows):
    roles, frames = defaultdict(list), defaultdict(list)
    for row in rows:
        roles[row["role"]].append(row)
        frames[row["episode"], row["frame"]].append(row)

    def arrays(group):
        y = np.asarray([r["label"] for r in group], dtype=bool)
        guess = np.asarray([[r["probabilities"][a] >= .5 for a in ARMS] for r in group])
        return y, guess

    numerators = np.zeros((len(METRICS), len(ARMS)))
    denominators = np.zeros(len(METRICS), dtype=int)
    for group in roles.values():
        y, guess = arrays(group)
        if y.any() and not y.all():
            numerators[0] += .5 * (guess[y].mean(axis=0) + (~guess[~y]).mean(axis=0))
            denominators[0] += 1
    for group in frames.values():
        y, guess = arrays(group)
        if y.any() and not y.all():
            numerators[1] += (guess == y[:, None]).all(axis=0)
            denominators[1] += 1
            numerators[2] += guess[~y].sum(axis=0)
            denominators[2] += (~y).sum()
    return numerators, denominators


def compare(groups, draws):
    task_ids = sorted(groups)
    stats = [summarize_task(groups[k]) for k in task_ids]
    numerators = np.stack([n for n, _ in stats])
    denominators = np.stack([d for _, d in stats])
    original = numerators.sum(axis=0) / denominators.sum(axis=0)[:, None]
    # Keep every frame, episode and arm in a sampled task together.
    resample = np.random.default_rng(20261207).integers(len(task_ids), size=(draws, len(task_ids)))
    boot_total = numerators[resample].sum(axis=1)
    boot_count = denominators[resample].sum(axis=1)[..., None]
    with np.errstate(invalid="ignore"):
        bootstrap = boot_total / boot_count
    changes = {}
    for j, control in enumerate(ARMS[:-1]):
        changes[control] = {}
        for k, metric in enumerate(METRICS):
            delta = bootstrap[:, k, -1] - bootstrap[:, k, j]
            a, b = np.nanquantile(delta, [.025, .975])
            changes[control][metric] = dict(
                delta_points=100 * float(original[k, -1] - original[k, j]),
                percentile95_points=[100 * float(a), 100 * float(b)],
                valid_draws=int(np.isfinite(delta).sum()),
            )
    return original, changes


def verify(fit, dst):
    proof = read(fit/"verified.json")
    raw = fit/"clean_validation_predictions.json"
    assert sha(raw) == proof["predictions_sha256"]
    assert proof["plus_training_inputs"] == proof["policy_rollouts"] == 0
    by_task = defaultdict(list)
    for row in read(raw):
        assert row["split"] == "validation" and set(row["probabilities"]) == set(ARMS)
        by_task[row["task"]].append(row)
    assert set(by_task) == set(range(10))
    original, changes = compare(by_task, draws=20000)
    for i, key in enumerate(METRICS):
        np.testing.assert_allclose(original[i], [proof["scores"][a][key] for a in ARMS], rtol=0, atol=1e-12)
    write(dst, dict(fit_sha256=sha(fit/"verified.json"), predictions_sha256=sha(raw), seed=20261207,
                    draws=20000, unit="LIBERO-10 task, all episode frames and policy arms kept together",
                    paired_delta_vs=changes, protocol_gate=proof["local_gate"],
                    limitations="Descriptive intervals on ten tasks, no OOD policy score and no change to the locked gate."))
    print(changes)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("fit", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    verify(args.fit, args.out)
