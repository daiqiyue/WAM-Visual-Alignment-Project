"""Score the frozen two-object search against independently held-out clean positions."""

from collections import defaultdict
import sys

import numpy as np

from v33.common import digest, now, sha, write
from v166_clean_object_motion_readout.probe import read, slurm_done

from .probe import BASE, GRID, METHODS, VIEWS, checked


def two_peaks(scores):
    first = GRID[scores.argmax(axis=-1)]
    separated = np.linalg.norm(GRID - first[..., None, :], axis=-1) >= .99 / 14
    second = GRID[np.where(separated, scores, -np.inf).argmax(axis=-1)]
    return np.stack([first, second], axis=-2)


def match(prediction, target):
    direct = np.linalg.norm(prediction - target, axis=-1)
    reversed_order = np.linalg.norm(prediction - target[..., ::-1, :], axis=-1)
    return np.where((direct.sum(axis=-1) <= reversed_order.sum(axis=-1))[..., None], direct, reversed_order) * 256


def audit(job):
    slurm_done(job)
    assert np.allclose(match(GRID[[11, 155]], GRID[[155, 11]]), 0)
    trial = np.full(196, -1.)
    trial[[11, 155]] = [2., 1.]
    assert np.array_equal(two_peaks(trial), GRID[[11, 155]])
    plan = checked()
    folder = BASE / f'GPU_{job}'
    receipt = read(folder / 'completed.json')
    source = folder / 'predictions.npz'
    assert receipt['plan'] == plan['identity_sha256'] and receipt['job'] == job
    assert receipt['original_clean_only'] and receipt['actual_first_reader_verified']
    assert receipt['validation_target_inputs'] == receipt['policy_updates'] == receipt['new_rollouts'] == 0
    assert sha(source) == receipt['predictions_sha256']
    rows = read(plan['labels'])['rows']
    for split in ('train', 'validation'):
        assert receipt[f'{split}_windows_sha256'] == digest([r['window'] for r in rows[split]])
    targets = (np.asarray([r['centers'] for r in rows['validation']]).swapaxes(1, 2) + .5) / 256.
    windows = [r['window'] for r in rows['validation']]
    groups = defaultdict(list)
    for index, win in enumerate(windows):
        groups[win['episode_index']].append(index)
    assert len(groups) == plan['coverage']['validation']['episodes']

    errors = {}
    positions = {}
    with np.load(source, allow_pickle=False) as data:
        assert set(data.files) == set(METHODS)
        for arm in METHODS:
            assert data[arm].shape == (len(windows), len(VIEWS), len(GRID)) and np.isfinite(data[arm]).all()
            positions[arm] = two_peaks(data[arm])
            errors[arm] = match(positions[arm], targets)

    results = {}
    rng = np.random.default_rng(182)
    samples = rng.integers(0, len(groups), (5000, len(groups)))
    for view_index, view in enumerate(VIEWS + ('both',)):
        measured = {arm: values if view == 'both' else values[:, view_index] for arm, values in errors.items()}
        episode_errors = {arm: np.asarray([v[g].mean() for g in groups.values()]) for arm, v in measured.items()}
        difference = episode_errors['pose_task_and_visual'] - episode_errors['pose_task']
        results[view] = dict(mean_px={arm: float(v.mean()) for arm, v in episode_errors.items()},
                             within_one_token={arm: int((v <= 256 / 14).sum()) for arm, v in measured.items()},
                             object_views=measured['pose_task'].size,
                             paired_mean_px=float(difference.mean()),
                             paired_episode_descriptive_interval_px=np.quantile(difference[samples].mean(axis=1), [.025, .975]).tolist(),
                             episodes_improved=int((difference < 0).sum()), episodes=len(groups))
    output = BASE / 'verified.json'
    assert not output.exists()
    write(output, dict(utc=now(), job=job, source_sha256=sha(source), original_clean_only=True,
         metrics=results, policy_updates=0, new_rollouts=0, rows=[dict(window=w, same_kind=row['same_kind'],
         predictions={m: p[i].tolist() for m, p in positions.items()}, errors_px={m: e[i].tolist() for m, e in errors.items()})
         for i, (w, row) in enumerate(zip(windows, rows['validation'], strict=True))]))
    print(results, flush=True)


if __name__ == '__main__':
    audit(sys.argv[1])
