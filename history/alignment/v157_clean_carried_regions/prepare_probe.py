"""Lock same-image moving versus stationary point pairs from original clean videos."""

import json
import os
from pathlib import Path

import cv2
import numpy as np

from v6.data import Windows
from v33.common import ROOT, digest, now, sha, write
from v128_clean_motion_prior.retrieval import read_episode

from .mine import BASE, GEOMETRY, OFFSETS, camera_in_grip, external_frames, forward_backward, pixels


PLAN = BASE / 'probe_plan.json'


def read(path):
    return json.loads(path.read_text())


def stationary_points(frames):
    corners = cv2.goodFeaturesToTrack(frames[0], 500, .01, 4)
    if corners is None:
        return np.zeros((0, 2), dtype=np.float32)
    initial = corners[:, 0]
    keep = np.ones(len(corners), dtype=bool)
    for image in frames[1:]:
        landing, valid = forward_backward(frames[0], image, corners)
        keep &= valid & (np.linalg.norm(landing[:, 0] - initial, axis=-1) <= 1.)
    return initial[keep]


def match(moving, stationary, grip, corners):
    if not len(stationary):
        return None
    target = np.asarray(moving)
    negative = np.asarray(stationary)
    distance = np.linalg.norm(target[:, None] - negative[None], axis=-1)
    pos_rad = np.linalg.norm(target - grip, axis=-1)
    neg_rad = np.linalg.norm(negative - grip, axis=-1)
    radius_diff = np.abs(pos_rad[:, None] - neg_rad[None])
    values = []
    for uv in (target, negative):
        x, y = np.rint(uv).astype(int).T
        values.append(np.log(corners[y, x].clip(1e-7)))
    strength_diff = np.abs(values[0][:, None] - values[1][None])
    legal = (distance >= 18) & (distance <= 56) & (radius_diff <= 12) & (strength_diff <= 1.4)
    if not legal.any():
        return None
    i, j = np.unravel_index(np.where(legal, radius_diff / 12 + strength_diff / 1.4 + distance / 56, np.inf).argmin(), legal.shape)
    return target[i], negative[j], float(distance[i, j]), float(radius_diff[i, j]), float(strength_diff[i, j])


def tests():
    field = np.full((256, 256), 1e-2)
    res = match([[108, 100]], [[109, 100], [92, 118], [94, 100], [75, 100]], [100,100], field)
    assert res is not None and np.array_equal(res[1], [92,118])
    assert match([[108, 100]], [[109, 100]], [100,100], field) is None
    return dict(reject_adjacent_token_and_improper_pose_matches=True)


def prepare(rows, split, geometry):
    data = Windows(split)
    episodes = {e['episode_index']: e for e in data.episodes}
    cases, missed = [], []
    for row in rows:
        if not row['points']:
            continue
        episode = row['episode']
        spec = episodes[episode]
        states, _ = read_episode(data, spec)
        frame = row['anchor']
        external = geometry['camera_calibration'][spec['instruction']]['geometry']['external']
        images = external_frames(data, episode, [row['close'] + t for t in OFFSETS])
        transform = camera_in_grip(states[frame], external)
        grip = pixels(np.zeros((1, 3)), transform, external['fovy'])[0][0]
        candidates = [r['anchor_px'] for r in row['points']]
        pair = match(candidates, stationary_points(images), grip, cv2.cornerMinEigenVal(images[0], 5))
        if pair is None:
            missed.append([episode, frame])
            continue
        pos, neg, space, radius, contrast = pair
        # The side assignment is independent of position, task and near-gripper distance.
        correct = int(digest(['v157_order', episode, frame])[-1], 16) % 2
        coords = [neg, pos] if correct == 1 else [pos, neg]
        cases.append(dict(window=dict(episode_index=episode, frame=frame, task_index=spec['task_index'], split=split),
                          pair_px=[point.tolist() for point in coords], correct=int(correct), grip_px=grip.tolist(),
                          match=dict(separation_px=space, radial_diff_px=radius, log_texture_difference=contrast)))
    return dict(rows=cases, without_control=missed)


def main():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES') and not PLAN.exists()
    cv2.setNumThreads(1)
    checked = read(BASE / 'expanded_verified.json')
    evidence = BASE / f"EXPAND_{checked['cpu_job']}" / 'completed.json'
    assert sha(evidence) == checked['completed_sha256'] and checked['first_events_unchanged']
    raw = read(evidence)
    assert raw['only_original_clean'] and raw['new_policy_updates'] == raw['new_rollouts'] == 0
    geometry = read(GEOMETRY)
    inputs = (Path(__file__), evidence, GEOMETRY, ROOT / 'dataset_split_v3.json', BASE / 'expanded_verified.json',
              BASE / 'probe.py', BASE / 'PROBE_GPU.sbatch', BASE / 'audit_probe.py', BASE / 'AUDIT_PROBE_CPU.sbatch')
    cases = {s: prepare(raw['results'][s]['rows'], s, geometry) for s in ('train', 'validation')}
    coverage = {}
    for split, item in cases.items():
        windows = [r['window'] for r in item['rows']]
        coverage[split] = dict(events=len(windows), episodes=len({r['episode_index'] for r in windows}),
                               tasks=len({r['task_index'] for r in windows}), excluded=len(item['without_control']))
    assert not {r['window']['episode_index'] for r in cases['train']['rows']} & {r['window']['episode_index'] for r in cases['validation']['rows']}
    eligible = coverage['train']['episodes'] >= 45 and coverage['validation']['episodes'] >= 10 and coverage['validation']['tasks'] >= 4
    plan = dict(utc=now(), job=os.environ['SLURM_JOB_ID'], clean_only=True, tests=tests(), cases=cases, coverage=coverage,
                eligible=eligible, sources={str(p): sha(p) for p in inputs},
                comparison='image-free current-pose/position design versus same design plus frozen H17 or actual first reader',
                primary='episode-macro log loss of first-reader-plus-geometry vs geometry only, fixed L2; report per-task coverage')
    plan['identity_sha256'] = digest(plan)
    write(PLAN, plan)
    print(coverage, 'eligible=', eligible, flush=True)


if __name__ == '__main__':
    main()
