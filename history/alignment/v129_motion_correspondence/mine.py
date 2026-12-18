"""Find pose-matched clean pairs with different demonstrated action similarity."""

from dataclasses import dataclass
import json
import os
from pathlib import Path
from statistics import median

import numpy as np

from v6.data import Windows
from v33.common import ROOT, digest, now, sha, write
from v124_future_noise_medoid.consensus import normalized_actions
from v128_clean_motion_prior.retrieval import HORIZON, pose, read_episode


BASE = Path(__file__).resolve().parent
PLAN = BASE / 'correspondences.json'
ACTION_MARGIN = .025


@dataclass
class Episode:
    identifier: int
    task: int
    pose: np.ndarray
    action: np.ndarray


def pack(data, scales=None):
    by_task = {}
    fitted = {} if scales is None else None
    for task, group in data.groups.items():
        episodes = []
        for spec in group:
            state, action = read_episode(data, spec)
            assert len(state) >= HORIZON
            n = len(state) - HORIZON + 1
            actions = normalized_actions(action, data.stats)
            chunk = actions[np.arange(n)[:, None] + np.arange(HORIZON)[None, :]]
            # Preserve relative strength and finger changes when mining action similarity.
            episodes.append(Episode(spec['episode_index'], task, pose(state[:n]), chunk.astype(np.float32)))
        if scales is None:
            assert data.split == 'train'
            fitted[task] = np.maximum(np.concatenate([r.pose for r in episodes]).std(axis=0), .01)
            scale = fitted[task]
        else:
            scale = scales[task]
        for episode in episodes:
            episode.pose /= scale
        by_task[task] = {r.identifier: r for r in episodes}
    return by_task, fitted


def distances(origin, neighbors):
    return np.sqrt(np.mean((neighbors - origin) ** 2, axis=-1))


def select(options):
    # Both partners must have comparable pose distances to the anchor.
    ordered = sorted(options, key=lambda e: (e[1], e[0]))[:12]
    positives = sorted(ordered, key=lambda e: (e[2], e[1], e[0]))
    for pos in positives:
        pool = [neg for neg in ordered if neg[0] != pos[0] and neg[2] - pos[2] >= ACTION_MARGIN
                and abs(neg[1] - pos[1]) <= .015 + .25 * max(neg[1], pos[1])]
        if pool:
            neg = min(pool, key=lambda e: (-e[2], abs(e[1] - pos[1]), e[0]))
            return pos, neg
    return None


def mine(data, bank, indices):
    sample, misses = [], []
    for index in indices:
        spec = data.spec(index)
        task, ep, frame = (spec[k] for k in ('task_index', 'episode_index', 'frame'))
        origin = bank[task][ep]
        if frame >= len(origin.pose):
            misses.append(dict(index=index, reason='tail_without_full_action_chunk'))
            continue
        options = []
        for member in bank[task].values():
            if member.identifier == ep:
                continue
            xy = distances(origin.pose[frame], member.pose)
            match = int(xy.argmin())
            diff = member.action[match] - origin.action[frame]
            action_rms = float(np.sqrt(np.mean(diff ** 2)))
            options.append((member.identifier, float(xy[match]), action_rms, match))
        choices = select(options)
        if choices is None:
            misses.append(dict(index=index, reason='no_pose_matched_action_difference'))
            continue
        pos, neg = choices
        info = lambda z: dict(episode_index=z[0], frame=z[3], task_index=task, split=data.split,
                              pose_RMS=z[1], action_RMS=z[2])
        assert len({ep, pos[0], neg[0]}) == 3
        sample.append(dict(index=index, anchor=spec, positive=info(pos), negative=info(neg)))
    return sample, misses


def summarize(matches, misses):
    return dict(matches=len(matches), misses=len(misses), anchor_episodes=len({x['anchor']['episode_index'] for x in matches}),
                tasks=len({x['anchor']['task_index'] for x in matches}),
                median_positive_pose_RMS=median(r['positive']['pose_RMS'] for r in matches),
                median_negative_pose_RMS=median(r['negative']['pose_RMS'] for r in matches),
                median_positive_action_RMS=median(r['positive']['action_RMS'] for r in matches),
                median_negative_action_RMS=median(r['negative']['action_RMS'] for r in matches))


def self_test():
    hits = [(1, .05, .04, 13), (2, .055, .16, 12), (3, .7, .7, 9)]
    picked = select(hits)
    assert picked == tuple(hits[:2])
    assert select([(1, .05, .04, 0), (2, .8, .7, 0)]) is None
    return dict(pose_matched_negatives=True, distant_pose_negative_rejected=True)


def run():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES') and not PLAN.exists()
    tests = self_test()
    train, val = Windows('train'), Windows('validation')
    train_support = {r['episode_index'] for r in train.episodes}
    val_support = {r['episode_index'] for r in val.episodes}
    assert len(train_support) == 308 and len(val_support) == 71 and not train_support & val_support
    training, scales = pack(train)
    validation, _ = pack(val, scales)
    found, misses = mine(train, training, range(5000, 10000))
    held, held_misses = mine(val, validation, range(142))
    assert found and held and len(found) + len(misses) == 5000 and len(held) + len(held_misses) == 142
    assert all(x[key]['episode_index'] in train_support for x in found for key in ('anchor', 'positive', 'negative'))
    assert all(x[key]['episode_index'] in val_support for x in held for key in ('anchor', 'positive', 'negative'))
    report = dict(utc=now(), state='mined_clean_cross_episode_correspondence', cpu_job=os.environ['SLURM_JOB_ID'],
                  cpu_step=os.environ.get('SLURM_STEP_ID'), clean_only=True, model_or_plus_data_read=False,
                  normalized_action_margin=ACTION_MARGIN, split_sha256=sha(ROOT/'dataset_split_v3.json'),
                  source_sha256=sha(__file__), tests=tests, train=summarize(found, misses), validation=summarize(held, held_misses),
                  records=found, missing_train=misses, validation_records=held, missing_validation=held_misses)
    report['identity_sha256'] = digest(report)
    write(PLAN, report)
    print(report['train'], report['validation'], flush=True)


if __name__ == '__main__':
    run()
