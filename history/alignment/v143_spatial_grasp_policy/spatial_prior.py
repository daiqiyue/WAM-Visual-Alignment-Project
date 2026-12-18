"""Compute image-free location references for the locked clean heatmap holdout."""

from argparse import ArgumentParser
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np


BASE = Path(__file__).resolve().parent
PLAN = BASE / 'plan.json'
VISIBILITY = BASE.parent / 'v142_projected_grasp/hand_visibility_coverage.json'
GRID_SIZE = 14


def make_grid():
    center = (np.arange(GRID_SIZE) + .5) * 2 / GRID_SIZE - 1
    x, y = np.meshgrid(center, center)
    return np.stack((x.flatten(), y.flatten()), axis=-1)


def probabilities(rows, grid, sigma):
    xy = np.array([r['label_xy'] for r in rows], dtype=np.float64)
    xy_to_patch = (xy[:, None] - grid) * GRID_SIZE / 2
    weighted = -np.square(xy_to_patch).sum(-1) / (2 * sigma**2)
    mass = np.exp(weighted - weighted.max(axis=-1, keepdims=True))
    return xy, mass / mass.sum(axis=-1, keepdims=True)


def score(prior, held, xy, grid, rows):
    kl = (held * (np.log(held) - np.log(prior))).sum(-1)
    distance = np.linalg.norm(prior @ grid - xy, axis=-1) * GRID_SIZE / 2
    return dict(kl=float(kl.mean()), target_error=float(distance.mean()), target_median=float(np.median(distance)),
                values=[dict(key=f"episode{r['episode']}:frame{r['frame']}", episode=r['episode'], task=r['task'],
                             kl=float(loss), error_tokens=float(err))
                        for r, loss, err in zip(rows, kl, distance, strict=True)])


def run():
    inputs = {p: p.read_bytes() for p in (PLAN, VISIBILITY)}
    plan, source = (json.loads(data) for data in inputs.values())
    assert plan['sources'][str(VISIBILITY)] == hashlib.sha256(inputs[VISIBILITY]).hexdigest()
    given = source['geometric_positive_rows']['train']
    assert len(given) == 1077 and len({r['episode'] for r in given}) == 283
    selected = {(r['episode'], r['frame']) for r in given}
    assert len(selected) == 1077 and selected == {(v['label']['episode'], v['label']['frame']) for v in plan['schedule'] if v['label']}
    test = plan['hold_target']
    assert len(test) == 124 and len({r['episode'] for r in test}) == 71 and {r['delay'] for r in test} == {8}
    assert {r['episode'] for r in given}.isdisjoint({r['episode'] for r in test})
    grid = make_grid()
    sigma = plan['target_sigma_tokens']
    xy, held = probabilities(test, grid, sigma)
    horizon = [r for r in given if r['delay'] == 8]
    _, horizon_dist = probabilities(horizon, grid, sigma)
    tasks = np.array([r['task'] for r in horizon])
    task_priors = {task: horizon_dist[tasks == task].mean(0) for task in range(10)}
    priors = dict(uniform=np.full_like(held, 1 / len(grid)), global_delay8=np.broadcast_to(horizon_dist.mean(0), held.shape),
                  task_delay8=np.stack([task_priors[r['task']] for r in test]))
    assert all(np.allclose(np.sum(pdf, axis=-1), 1.) for pdf in priors.values())
    output = dict(sources={str(p): hashlib.sha256(value).hexdigest() for p, value in inputs.items()},
                  scope='original clean task and heatmap geometry; no images, model predictions, robot or Plus recordings',
                  mean_reference='task_delay8', fit_examples=len(horizon), fit_per_task=dict(sorted(Counter(tasks.tolist()).items())),
                  holdout_examples=len(test), priors={k: score(v, held, xy, grid, test) for k, v in priors.items()})
    return output


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('output', type=Path)
    path = cli.parse_args().output
    result = run()
    with path.open('x') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')
    print({key: (prior['kl'], prior['target_error'], prior['target_median']) for key, prior in result['priors'].items()})
