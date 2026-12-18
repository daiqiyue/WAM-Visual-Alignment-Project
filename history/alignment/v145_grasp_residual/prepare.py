"""Prepare episode-cross-fitted geometry priors for local clean visual supervision."""

from collections import Counter, defaultdict
import os
from pathlib import Path

import numpy as np

from v6.data import Windows
from v33.common import ROOT, digest, now, sha, write
from v94_parallel_predictive_evaluation.result_audit.audit import read
from v128_clean_motion_prior.retrieval import read_episode
from v144_grasp_choice.prepare import clock_clean


BASE = Path(__file__).resolve().parent
TARGETS = BASE / 'targets.json'
SCHEDULE = BASE.parent / 'v143_spatial_grasp_policy/plan.json'


def key(row):
    return (row['episode'], row['frame'])


def observed(entries, split):
    by_episode = defaultdict(list)
    result = [None] * len(entries)
    for i, row in enumerate(entries):
        assert row['split'] == split
        by_episode[row['episode']].append((i, row))
    dataset = Windows(split)
    for episode in dataset.episodes:
        number = episode['episode_index']
        pending = by_episode.get(number, ())
        if not pending:
            continue
        state, _ = read_episode(dataset, episode)
        for i, sample in pending:
            frame = sample['frame']
            assert sample['task'] == episode['task_index'] and frame < len(state)
            history = state[frame, :6] - state[max(0, frame-4), :6]
            result[i] = dict(**sample, anchor=frame, observed_state_and_pose_change=np.r_[state[frame], history].tolist())
    assert all(r is not None for r in result)
    return result


def summarize(rows, error):
    episodes = defaultdict(list)
    for row, value in zip(rows, error, strict=True):
        episodes[row['episode']].append(value)
    return dict(count=len(rows), episodes=len(episodes), mean=float(error.mean()), median=float(np.median(error)),
                mean_per_episode=float(np.mean([np.mean(x) for x in episodes.values()])),
                target_within_two_tokens=int((error <= 2).sum()),
                by_delay={str(delay): count for delay, count in sorted(Counter(r['delay'] for r in rows).items())})


def build():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES') and not TARGETS.exists()
    plan = read(SCHEDULE)
    assert plan['identity_sha256'] == digest({k: v for k, v in plan.items() if k != 'identity_sha256'})
    assert plan['clean_only'] and not plan['plus_used_for_selection']
    train_targets = {key(row['label']):row['label'] for row in plan['schedule'] if row['label'] is not None}
    train = observed(list(train_targets.values()), 'train')
    validation = observed(plan['hold_target'], 'validation')
    assert len(train) == 1077 and len(validation) == 124
    assert len({r['episode'] for r in train}) == 283 and len({r['episode'] for r in validation}) == 71
    assert not {r['episode'] for r in train} & {r['episode'] for r in validation}
    xy_train, xy_valid = (np.asarray([r['label_xy'] for r in rows]) for rows in (train, validation))
    priors = clock_clean(train, xy_train, validation)
    records, metrics = {}, {}
    for name, entries, targets, prediction in zip(('train', 'validation'), (train, validation), (xy_train, xy_valid), priors, strict=True):
        difference = 7 * (targets - prediction)
        metrics[name] = summarize(entries, np.linalg.norm(difference, axis=1))
        records[name] = [dict(**{k: row[k] for k in ('episode', 'task', 'frame', 'split', 'delay')}, label_xy=truth.tolist(),
                              prior_xy=prior.tolist(), residual_tokens=delta.tolist())
                         for row, truth, prior, delta in zip(entries, targets, prediction, difference, strict=True)]
    files = (Path(__file__), SCHEDULE, ROOT/'dataset_split_v3.json', ROOT/'alignment/v144_grasp_choice/prepare.py',
             ROOT/'alignment/v137_event_waypoint/mine.py', ROOT/'alignment/v128_clean_motion_prior/retrieval.py')
    result = dict(utc=now(), job=os.environ['SLURM_JOB_ID'], clean_only=True, future_delay_is_not_a_predictor=True,
                  training_pose_predictions_cross_fitted_by_episode=True, validation_fit_is_training_only=True,
                  matched_v143_schedule=plan['identity_sha256'], new_rollouts=0, new_policy_updates=0,
                  data=records, metrics=metrics, sources={str(p): sha(p) for p in files})
    result['identity_sha256'] = digest(result)
    write(TARGETS, result)
    restored = read(TARGETS)
    assert restored.pop('identity_sha256') == digest(restored)
    print(metrics, flush=True)


if __name__ == '__main__':
    build()
