"""Measure whether true grasp point differences explain clean action differences."""

from pathlib import Path
import os

import numpy as np

from v33.common import now, sha, write
from v94_parallel_predictive_evaluation.result_audit.audit import read
from v137_event_waypoint.mine import fit
from v141_clean_carry_targets.action_signal import commands
from v141_clean_carry_targets.pose_probe import LABEL, input_vector

from .prepare import BASE, PLAN


def samples(plan, labels, split):
    source = {(row['episode'], row['anchor']): row for row in labels['per_event'][split]}
    pairs = plan['cases'][split]
    windows = [source[w['episode_index'], w['frame']] for p in pairs for w in p['windows']]
    assert len(windows) == 2 * len(pairs) and all(row['split'] == split for row in windows)
    observed = input_vector(windows, 'task_elapsed_pose').reshape(len(pairs), 2, -1)
    action = commands(windows, split).reshape(len(pairs), 2, 8, 6)
    relevant = np.array([pair['candidate_xy'] for pair in pairs])
    relative = lambda x: x[:, 0] - x[:, 1]
    x = relative(observed)
    oracle = np.column_stack([x, relative(relevant)])
    return {'pose': x, 'oracle': oracle}, relative(action)


def run():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    plan, labels = read(PLAN), read(LABEL)
    assert plan['clean_only'] and labels['clean_only'] and not labels['Plus_data_read']
    assert sha(LABEL) == plan['sources'][str(LABEL)]
    train, actions = samples(plan, labels, 'train')
    test, truth = samples(plan, labels, 'validation')
    scores = {}
    for key, x in train.items():
        # Both orientations are algebraic copies of a pair, not independent demonstrations.
        y = actions.reshape(len(actions), -1)
        expected = fit(np.concatenate((x, -x)), np.concatenate((y, -y)), test[key]).reshape(truth.shape)
        error = np.abs(expected - truth)
        scores[key] = dict(first_four_translation=error[:, :4, :3].mean(axis=(1, 2)), full=error.mean(axis=(1, 2)))
    contrast = {}
    for name in scores['pose']:
        baseline, candidate = (scores[key][name] for key in ('pose', 'oracle'))
        diff = candidate - baseline
        rng = np.random.default_rng(144)
        draws = diff[rng.integers(len(diff), size=(10000, len(diff)))].mean(1)
        contrast[name] = dict(pose=float(baseline.mean()), oracle=float(candidate.mean()),
                              improved_pairs=int((diff < 0).sum()), pairs=len(diff), raw_delta=diff.tolist(),
                              descriptive_pair_interval=np.quantile(draws, [.025, .975]).tolist())
    out = BASE / 'clean_action_signal.json'
    assert not out.exists()
    write(out, dict(utc=now(), job=os.environ['SLURM_JOB_ID'], primary='first_four_translation',
                    status='clean_pair_action_association', original_clean_only=True, no_images=True, policy_updates=0, rollouts=0,
                    true_future_targets_revealed_only_to_oracle=True,
                    interval_limit='Pairs may share an episode, so the interval is descriptive.',
                    scores=contrast, source_sha256={str(p): sha(p) for p in (PLAN, LABEL, Path(__file__))}))
    print({k: {m: v for m, v in a.items() if m != 'raw_delta'} for k, a in contrast.items()}, flush=True)


if __name__ == '__main__':
    run()
