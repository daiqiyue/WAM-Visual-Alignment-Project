"""Measure local-frame robot motion targets from recorded clean demonstrations."""

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

from v6.data import Windows
from v33.common import ROOT, digest, now, sha, write


BASE = Path(__file__).resolve().parent
OUT = BASE / 'clean_target_audit.json'
OFFSETS = np.asarray([2, 4, 6, 8])
START, LAST = 5000, 10000


def targets(states, frame):
    end = frame + OFFSETS
    valid = end < len(states)
    future = states[np.minimum(end, len(states) - 1), :3] - states[frame, :3]
    local = Rotation.from_rotvec(states[frame, 3:6]).inv().apply(future)
    local[~valid] = 0.
    assert local.shape == (4, 3) and np.isfinite(local).all()
    return local.astype(np.float32), valid


def self_test():
    states = np.zeros((9, 8))
    states[:, 3:6] = [0., 0., np.pi / 2]
    states[:, 1] = np.arange(len(states)) * .01
    values, valid = targets(states, 0)
    assert valid.all() and np.allclose(values, np.c_[OFFSETS * .01, np.zeros((4, 2))])
    tail, valid = targets(states, 6)
    assert np.allclose(tail[0], [.02, 0., 0.]) and valid.tolist() == [True, False, False, False]
    assert not np.count_nonzero(tail[1:])
    # Relative labels are unchanged by translating and rotating the entire recorded world.
    rotate = Rotation.from_rotvec([.3, .2, -.1])
    moved = states.copy()
    moved[:, :3] = rotate.apply(states[:, :3]) + [2., -1., .5]
    moved[:, 3:6] = (rotate * Rotation.from_rotvec(states[:, 3:6])).as_rotvec()
    assert np.allclose(targets(moved, 0)[0], values, atol=1e-7)
    return dict(local_axes_verified=True, terminal_targets_masked=True, world_rigid_transform_invariance=True)


def source(data):
    episodes = {}
    for spec in data.episodes:
        episode = spec['episode_index']
        size = spec['length']
        path = data.root / f'data/chunk-000/episode_{episode:06d}.parquet'
        frame = pd.read_parquet(path, columns=['observation.state', 'frame_index', 'episode_index'])
        assert len(frame) == size and (frame['episode_index'] == episode).all()
        assert np.array_equal(frame['frame_index'], np.arange(size))
        value = np.stack(frame['observation.state']).astype(np.float64)
        assert value.shape == (size, 8) and np.isfinite(value).all()
        episodes[episode] = value
    return episodes


def rows(data, episodes, indices):
    values, valid, velocity, support = [], [], [], []
    for index in indices:
        spec = data.spec(index)
        track = episodes[spec['episode_index']]
        frame = spec['frame']
        target, mask = targets(track, frame)
        past = min(frame, 2)
        difference = (track[frame, :3] - track[frame - past, :3]) / max(past, 1)
        past_velocity = Rotation.from_rotvec(track[frame, 3:6]).inv().apply(difference)
        values.append(target)
        valid.append(mask)
        velocity.append(OFFSETS[:, None] * past_velocity)
        support.append((spec['episode_index'], frame))
    return np.stack(values), np.stack(valid), np.stack(velocity), support


def summarize(values, valid, velocity, scales):
    count = valid.sum(axis=0)
    distance = np.linalg.norm(values, axis=-1)
    mean = (distance * valid).sum(axis=0) / count
    return dict(valid_counts=count.tolist(), mean_magnitude_by_horizon=mean.tolist(),
                zero_motion_normalized_MSE=float((((values / scales) ** 2)[valid]).mean()),
                past_velocity_normalized_MSE=float(((((values - velocity) / scales) ** 2)[valid]).mean()),
                zero_motion_by_horizon=[float(((values[:, i][valid[:, i]] / scales[i]) ** 2).mean()) for i in range(4)])


def run():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    assert not OUT.exists()
    tests = self_test()
    train, validation = Windows('train'), Windows('validation')
    assert train.root == validation.root
    metadata = train.root / 'meta/info.json'
    schema = json.loads(metadata.read_text())['features']['observation.state']
    assert schema['names']['motors'][:6] == ['x', 'y', 'z', 'axis_angle1', 'axis_angle2', 'axis_angle3']
    train_poses, val_poses = source(train), source(validation)
    assert len(train_poses) == 308 and len(val_poses) == 71 and not train_poses.keys() & val_poses.keys()
    values, valid, velocity, support = rows(train, train_poses, range(START, LAST))
    assert len({episode for episode, _ in support}) == 308
    scales = np.maximum(np.sqrt((values.astype(np.float64) ** 2).sum(axis=0) / valid.sum(axis=0)[:, None]), 0.001)
    v, m, prev, v_support = rows(validation, val_poses, range(len(val_poses) * 2))
    assert len({episode for episode, _ in v_support}) == 71
    p = dict(utc=now(), status='verified_clean_geometry_targets', cpu_job=os.environ['SLURM_JOB_ID'],
             split_sha256=sha(ROOT / 'dataset_split_v3.json'), metadata_sha256=sha(metadata), source_sha256=sha(__file__),
             clean_only=True, target='actual XYZ change in the current end-effector frame, offsets 2/4/6/8',
             nominal_horizon_frames=OFFSETS.tolist(), coordinate_order=schema['names']['motors'],
             train_episodes=len(train_poses), validation_episodes=len(val_poses), train_windows=len(support),
             train_distinct_windows=len(set(support)), validation_windows=len(v_support), normalization_RMS_train_only=scales.tolist(),
             train=summarize(values, valid, velocity, scales), validation=summarize(v, m, prev, scales),
             tests=tests, Plus_data_read=False, RGB_read=False)
    p['identity_sha256'] = digest(p)
    write(OUT, p)
    print(p, flush=True)


if __name__ == '__main__':
    run()
