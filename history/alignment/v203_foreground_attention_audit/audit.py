"""Compare dense original-clean silhouettes and centre sites on cached policy attention."""

from collections import defaultdict
from pathlib import Path
import sys

import numpy as np

from v33.common import digest, now, sha, write
from v166_clean_object_motion_readout.probe import read, slurm_done
from v189_action_attention_intent import probe as intent
from v201_clean_foreground_support import masks


BASE = Path(__file__).resolve().parent
PLAN = BASE / 'plan.json'
SHIFT = (5, 7)


def density(attention, mask):
    area = float(mask.sum())
    assert area > 0
    return (attention @ mask.astype(np.float64)) * (mask.size / area)


def rank(values, moving):
    delta = values[moving] - values[1 - moving]
    return np.where(np.abs(delta) < 1e-12, .5, (delta > 0).astype(float))


def self_test():
    a = np.full((4, 196), 1 / 196)
    small, large = np.zeros(196), np.zeros(196)
    small[0] = 20000
    large[7:17] = 60000
    np.testing.assert_allclose(density(a, small), np.ones(4), atol=1e-12)
    np.testing.assert_allclose(density(a, large), np.ones(4), atol=1e-12)
    a[:, 0] += .1
    a /= a.sum(axis=1, keepdims=True)
    assert (rank(np.stack([density(a, small), density(a, large)]), 0) == 1).all()


def freeze():
    self_test()
    proof = intent.BASE / 'verified.json'
    prepared = intent.checked()
    verified = read(proof)
    run = intent.BASE / f"GPU_{verified['job']}"
    evidence, attention = (run / name for name in ('completed.json', 'wrist_attention.npy'))
    assert sha(evidence) == verified['source_sha256'] and sha(attention) == read(evidence)['map_sha256']
    files = [Path(__file__), BASE / 'AUDIT_CPU.sbatch', intent.PLAN, proof, evidence, attention, Path(prepared['labels']),
             masks.PLAN, masks.BASE / 'recovery_submission.json']
    p = dict(utc=now(), original_clean_only=True, attention=str(attention), cached_job=verified['job'],
             attention_labels=str(prepared['labels']), receipts=dict(silhouettes=str(masks.BASE / 'verified.json')),
             windows=len(verified['rows']), support_comparison='both wrist silhouettes required, same cached queries and windows',
             fixed_shift_yx=list(SHIFT), bootstrap_seed=203, bootstrap_draws=10_000,
             sources={str(path): sha(path) for path in files})
    assert not PLAN.exists()
    p['identity_sha256'] = digest(p)
    write(PLAN, p)


def boot_average(rows, fields, draws, seed):
    groups = defaultdict(list)
    for row in rows:
        groups[row['episode']].append(row)
    rng = np.random.default_rng(seed)
    sampled = rng.integers(0, len(groups), size=(draws, len(groups)))
    result = {}
    for field in fields:
        by_episode = np.array([np.mean([r[field] for r in values], axis=0) for values in groups.values()])
        result[field] = dict(mean=by_episode.mean(axis=0).tolist(),
                             episode95=np.quantile(by_episode[sampled].mean(axis=1), [.025, .975], axis=0).tolist())
    return result


def mask_index(proof):
    grids = {}
    for receipt, checksum in proof['sources'].items():
        assert sha(receipt) == checksum
        task = read(receipt)
        assert task['plan'] == proof['plan'] and sha(task['coverage']) == task['coverage_sha256']
        assert task['synthetic_rgb_persisted'] == task['policy_updates'] == task['new_policy_rollouts'] == 0
        with np.load(task['coverage'], allow_pickle=False) as archive:
            values = archive['coverage']
        assert values.shape == (len(task['rows']), 196) and values.dtype == np.uint16
        for row, value in zip(task['rows'], values, strict=True):
            if row['split'] != 'validation' or row['camera'] != 'wrist_image':
                continue
            key = (row['episode'], row['frame'], row['object'])
            assert key not in grids and value.sum() > 0
            grids[key] = value
    return grids


def run(audit_job):
    self_test()
    slurm_done(audit_job)
    p = read(PLAN)
    assert p['identity_sha256'] == digest({k: v for k, v in p.items() if k != 'identity_sha256'})
    assert all(sha(path) == expected for path, expected in p['sources'].items())
    receipt = Path(p['receipts']['silhouettes'])
    proof = read(receipt)
    assert proof['original_clean_only'] and proof['plan'] == masks.checked()['identity_sha256']
    grids = mask_index(proof)
    cases = read(p['attention_labels'])['rows']['validation']
    attention = np.load(p['attention'], allow_pickle=False)
    assert attention.shape == (len(cases), 4, 196) and len(cases) == p['windows']
    np.testing.assert_allclose(attention.sum(axis=-1), 1, atol=2e-6, rtol=0)
    rows = []
    excluded = []
    for case, a in zip(cases, attention, strict=True):
        window = case['window']
        assert window['split'] == 'validation'
        episode, frame, task = (window[key] for key in ('episode_index', 'frame', 'task_index'))
        names = [r['name'] for r in case['objects']]
        keys = [(episode, frame, name) for name in names]
        if any(key not in grids for key in keys):
            excluded.append(dict(episode=episode, frame=frame, task=task, missing=[key[-1] for key in keys if key not in grids]))
            continue
        a = a.astype(np.float64)
        true = np.stack([grids[key] for key in keys])
        moved = np.roll(true.reshape(2, 14, 14), SHIFT, axis=(1, 2)).reshape(2, 196)
        coarse = intent.support(case)
        density_dense = np.stack([density(a, mask) for mask in true])
        density_shift = np.stack([density(a, mask) for mask in moved])
        density_coarse = (196 * a[:, coarse].mean(axis=-1)).T
        who = int(case['second_moves'])
        dense_rank, coarse_rank = rank(density_dense, who), rank(density_coarse, who)
        rows.append(dict(episode=episode, frame=frame, task=task, objects=names, moving=who,
                         coarse_area_fraction=(np.take_along_axis(true, coarse, axis=1).sum(axis=1) / true.sum(axis=1)).tolist(),
                         dense_moving_above_still=dense_rank.tolist(), coarse_moving_above_still=coarse_rank.tolist(),
                         dense_minus_coarse_rank=(dense_rank - coarse_rank).tolist(),
                         dense_moving_foreground_density=density_dense[who].tolist(),
                         dense_moving_minus_shift=(density_dense[who] - density_shift[who]).tolist(),
                         shifted_on_registered_objects=(moved[:, true.any(axis=0)].sum(axis=1) / moved.sum(axis=1)).tolist()))
    assert rows and len(rows) + len(excluded) == len(cases)
    fields = ('dense_moving_above_still', 'coarse_moving_above_still', 'dense_minus_coarse_rank',
              'dense_moving_foreground_density', 'dense_moving_minus_shift', 'coarse_area_fraction',
              'shifted_on_registered_objects')
    stats = boot_average(rows, fields, p['bootstrap_draws'], p['bootstrap_seed'])
    report = dict(utc=now(), plan=p['identity_sha256'], full_silhouette_receipt_sha256=sha(receipt),
                  original_clean_only=True, cached_policies_unmodified=True, new_rollouts=0, policy_updates=0,
                  windows=len(rows), exclusions=excluded, distinct_episodes=len({row['episode'] for row in rows}),
                  tasks=sorted({row['task'] for row in rows}), by_original_episode=stats, rows=rows)
    write(BASE / 'verified.json', report)
    print({key: value for key, value in report.items() if key not in ('rows', 'exclusions')}, flush=True)


if __name__ == '__main__':
    freeze() if sys.argv[1] == '--freeze' else run(sys.argv[1])
