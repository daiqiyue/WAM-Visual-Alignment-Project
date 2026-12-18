"""Episode-balanced action retrieval from clean recorded proprioception only."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation


HORIZON = 8
NEIGHBORS = 5
ALPHAS = (0., .125, .25, .5)


def read_episode(data, spec):
    episode = spec['episode_index']
    path = data.root / f'data/chunk-000/episode_{episode:06d}.parquet'
    table = pd.read_parquet(path, columns=['observation.state', 'action', 'frame_index', 'episode_index'])
    assert np.array_equal(table['frame_index'], np.arange(spec['length'])) and (table['episode_index'] == episode).all()
    s, a = (np.stack(table[field]).astype(np.float32) for field in ('observation.state', 'action'))
    assert s.shape == (spec['length'], 8) and a.shape == (spec['length'], 7)
    assert np.isfinite(s).all() and np.isfinite(a).all()
    return s, a


def pose(state):
    # Use the relative orientation's rotation matrix to avoid quaternion sign ambiguity.
    rotation = Rotation.from_rotvec(state[..., 3:6]).as_matrix().reshape(-1, 9)
    return np.concatenate((state[..., :3], rotation, state[..., 6:]), axis=-1).astype(np.float32)


def motion(state, previous):
    current_rotation = Rotation.from_rotvec(state[..., 3:6])
    previous_rotation = Rotation.from_rotvec(previous[..., 3:6])
    delta_xyz = current_rotation.inv().apply(state[..., :3] - previous[..., :3])
    delta_rotation = (previous_rotation.inv() * current_rotation).as_rotvec()
    return np.concatenate((delta_xyz, delta_rotation, state[..., 6:] - previous[..., 6:]), axis=-1).astype(np.float32)


@dataclass
class TaskBank:
    poses: np.ndarray
    motion: np.ndarray
    histories: np.ndarray
    segments: np.ndarray
    actions: np.ndarray
    episodes: tuple
    pose_scale: np.ndarray
    motion_scale: np.ndarray

    def predict(self, current, previous):
        now = pose(current[None])[0] / self.pose_scale
        distance = np.mean((self.poses - now) ** 2, axis=-1)
        if previous is not None:
            change = motion(current[None], previous[None])[0] / self.motion_scale
            distance += .5 * np.mean((self.motion - change) ** 2, axis=-1)
            distance = np.where(self.histories, distance, np.inf)
        per_episode = np.minimum.reduceat(distance, self.segments[:-1])
        winners = np.argsort(per_episode, kind='stable')[:NEIGHBORS]
        assert np.isfinite(per_episode[winners]).all() and len(winners) == NEIGHBORS
        frames = [a + int(np.argmin(distance[a:b])) for a, b in zip(self.segments[winners], self.segments[winners + 1], strict=True)]
        weights = 1. / (0.05 + distance[frames])
        prediction = np.average(self.actions[frames], axis=0, weights=weights)
        return prediction, dict(nearest_episodes=[self.episodes[i] for i in winners], squared_distances=distance[frames].tolist())


def fit(data):
    assert data.split == 'train'
    banks = {}
    for group in data.groups.values():
        instructions = {spec['instruction'].strip().lower() for spec in group}
        assert len(instructions) == 1
        label = instructions.pop()
        states, motions, histories, actions, sizes, episodes = [], [], [], [], [], []
        for spec in group:
            s, a = read_episode(data, spec)
            n = len(s) - HORIZON + 1
            assert n > HORIZON
            relative = motion(s[:n], s[np.maximum(0, np.arange(n) - HORIZON)])
            states.append(pose(s[:n]))
            motions.append(relative)
            histories.append(np.arange(n) >= HORIZON)
            actions.append(a[np.arange(n)[:, None] + np.arange(HORIZON)[None, :]])
            sizes.append(n)
            episodes.append(spec['episode_index'])
        state, relative, has_history = map(np.concatenate, (states, motions, histories))
        # Per-task scale is fit from clean training trajectories and never updates online.
        pose_scale = np.maximum(state.std(axis=0), 1e-2)
        mov_scale = np.maximum(relative[has_history].std(axis=0), 2e-3)
        banks[label] = TaskBank(state / pose_scale, relative / mov_scale, has_history,
                               np.r_[0, np.cumsum(sizes)], np.concatenate(actions), tuple(episodes), pose_scale, mov_scale)
    assert len(banks) == 10 and sum(len(bank.episodes) for bank in banks.values()) == 308
    return banks


def blend(native, prior, alpha, stats):
    assert native.shape == prior.shape == (8, 7) and 0. <= alpha <= .5
    if alpha == 0.:
        return native.copy()
    mixed = native.copy()
    scaled = (1. - alpha) * native[:, :6] + alpha * prior[:, :6]
    lo, hi = np.asarray(stats['min'])[:6], np.asarray(stats['max'])[:6]
    mask = np.asarray(stats.get('mask', np.ones(7, dtype=bool)))[:6]
    mixed[:, :6] = np.where(mask, np.clip(scaled, lo, hi), scaled)
    assert np.array_equal(native[:, 6], mixed[:, 6]) and np.isfinite(mixed).all()
    return mixed


def self_test():
    p = np.zeros((8, 7), dtype=np.float32)
    p[:, 6] = 1.
    r = p.copy()
    r[:, :6], r[:, 6] = 2., 0.
    stats = dict(min=[-1.] * 7, max=[1.] * 7)
    assert np.array_equal(blend(p, r, 0., stats), p)
    assert np.allclose(blend(p, r, .25, stats)[:, :6], .5) and (blend(p, r, .25, stats)[:, 6] == 1.).all()
    p8 = np.zeros((1, 8)); r8 = p8.copy(); r8[0, 0] = .03
    assert np.allclose(motion(r8, p8)[0, :3], [.03, 0., 0.]) and pose(r8).shape == (1, 14)
    return dict(alpha_zero_exact=True, no_gripper_change=True, motion_relative_to_observed_pose=True)
