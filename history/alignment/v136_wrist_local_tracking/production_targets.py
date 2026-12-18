"""Prepare track labels for the identical clean update order used by the native control."""

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import os
from pathlib import Path

import cv2
import numpy as np

from v6.data import Windows
from v33.common import ROOT, digest, now, sha, write

from .mine import BASE, GRID, OFFSETS, tracking, wrist_frames


FIRST, LAST = 5000, 10000
ARRAY = BASE / 'train_track_targets_5000_9999.npz'
RECEIPT = BASE / 'train_track_targets_5000_9999.json'


def mine_episode(task):
    root, episode, length, requested = task
    cv2.setNumThreads(1)
    indices = {base + offset for base in requested for offset in (0, *OFFSETS) if base + offset < length}
    video = wrist_frames(root, episode, indices)
    trajectories = []
    for frame in sorted(requested):
        origin = video[frame]
        corners = cv2.goodFeaturesToTrack(origin, 360, .012, 4.)
        rows = []
        for offset in OFFSETS:
            if frame + offset in video:
                target, reason = tracking(origin, video[frame + offset], corners)
            else:
                target, reason = None, 'end_of_episode'
            rows.append((target, reason))
        trajectories.append((frame, rows))
    return episode, trajectories


def run():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    assert not ARRAY.exists() and not RECEIPT.exists()
    windows = Windows('train')
    specs = [windows.spec(index) for index in range(FIRST, LAST)]
    assert all(spec['split'] == 'train' for spec in specs)
    episodes = {e['episode_index']: e for e in windows.episodes}
    frame_lookup = defaultdict(list)
    for position, spec in enumerate(specs):
        frame_lookup[spec['episode_index'], spec['frame']].append(position)
    by_episode = defaultdict(set)
    for episode, frame in frame_lookup:
        by_episode[episode].add(frame)
    assert set(by_episode) == set(episodes) and len(episodes) == 308
    assert not set(by_episode) & {e['episode_index'] for e in Windows('validation').episodes}
    schedule = [(windows.root, ep, episodes[ep]['length'], by_episode[ep]) for ep in sorted(by_episode)]
    n, horizons = len(specs), len(OFFSETS)
    values = np.zeros((n, horizons, GRID**2, 2), dtype=np.float32)
    support = np.zeros((n, horizons, GRID**2), dtype=np.uint16)
    accepted = np.zeros((n, horizons), dtype=bool)
    rejects = [Counter() for _ in OFFSETS]
    with ProcessPoolExecutor(max_workers=int(os.environ['SLURM_CPUS_PER_TASK']), mp_context=get_context('spawn')) as pool:
        for count, (ep, paths) in enumerate(pool.map(mine_episode, schedule), 1):
            for frame, labels in paths:
                output = frame_lookup[ep, frame]
                for j, (target, why) in enumerate(labels):
                    if target is None:
                        rejects[j][why] += len(output)
                        continue
                    values[output, j] = target['residual']
                    support[output, j] = target['support']
                    accepted[output, j] = True
            if count % 25 == 0:
                print('PRODUCTION_TRACK_LABEL_EPISODES', count, flush=True)
    assert np.array_equal(accepted, (support > 0).any(axis=2)) and np.isfinite(values).all()
    assert not values[support == 0].any()
    episode_index = np.asarray([spec['episode_index'] for spec in specs], dtype=np.int32)
    frame = np.asarray([spec['frame'] for spec in specs], dtype=np.int32)
    task_index = np.asarray([spec['task_index'] for spec in specs], dtype=np.int32)
    payload = dict(index=np.arange(FIRST, LAST), episode_index=episode_index, frame=frame,
                   task_index=task_index, residual=values, support=support, accepted=accepted)
    tmp = ARRAY.with_suffix('.tmp.npz')
    assert not tmp.exists()
    np.savez_compressed(tmp, **payload)
    with np.load(tmp, allow_pickle=False) as found:
        assert all(np.array_equal(v, found[k]) for k, v in payload.items())
    tmp.replace(ARRAY)
    coverage = {}
    for j, offset in enumerate(OFFSETS):
        mask = accepted[:, j]
        valid_cells = support[:, j] > 0
        selected = values[:, j][valid_cells]
        coverage[offset] = dict(attempts=n, valid=int(mask.sum()), unique_episodes=len(np.unique(episode_index[mask])),
            tracks_by_task=np.bincount(task_index[mask], minlength=10).tolist(), unavailable=dict(rejects[j]),
            tracked_cells=int(valid_cells.sum()), local_motion_ge_2_px=int((np.linalg.norm(selected, axis=1)>=2).sum()))
    files = (Path(__file__), BASE/'mine.py', BASE/'PRODUCTION_TARGETS_CPU.sbatch', ROOT/'alignment/v6/data.py', ROOT/'dataset_split_v3.json')
    proof = dict(utc=now(), job=os.environ['SLURM_JOB_ID'], clean_train_only=True, Plus_frames=0,
                 no_labels_in_policy_input=True, start=FIRST, end_exclusive=LAST, source_hashes={str(path): sha(path) for path in files},
                 data_order_sha256=digest(specs), array_sha256=sha(ARRAY), unique_windows=len(frame_lookup),
                 offsets=list(OFFSETS), coverage=coverage)
    proof['identity_sha256'] = digest(proof)
    write(RECEIPT, proof)
    print(coverage, flush=True)


if __name__ == '__main__':
    run()
