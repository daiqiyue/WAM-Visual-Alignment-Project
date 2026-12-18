"""Test denser tracking and pose-selected geometry on the fixed clean release windows."""

from collections import Counter, defaultdict
import json
import os
from pathlib import Path

import cv2
import numpy as np

from v6.data import Windows
from v33.common import ROOT, digest, now, sha, write
from v128_clean_motion_prior.retrieval import read_episode
from v157_clean_carried_regions import mine as carried
from v161_clean_placement_tracks import mine as prior


BASE = Path(__file__).resolve().parent
ORIGINAL = prior.BASE / 'CPU_7201046'
ARMS = ('fixed_dense', 'pose_selected_dense')


def pose_triplet(release, state, closed, camera):
    """Select measurable pre-release parallax without RGB or future data."""
    stops = np.flatnonzero(~closed[max(0, release - 76):release])
    start = max(0, release - 76) + int(stops[-1]) + 5 if len(stops) else max(0, release - 72)
    times = np.arange(start, release - 3, 4, dtype=int)
    if len(times) < 3:
        return None
    cams = [carried.camera_in_grip(state[t], camera) for t in times]
    centers = np.asarray([carried.pixels(np.zeros((1, 3)), c, camera['fovy'])[0][0] for c in cams])
    visible = ((centers >= 3) & (centers <= 252)).all(axis=1)
    distance = np.linalg.norm(centers[:, None] - centers[None], axis=-1)
    winner, score = None, 0.
    for i in range(len(times) - 2):
        for j in range(i + 2, min(len(times), i + 9)):
            if not (visible[i] and visible[j]) or distance[i, j] < 4:
                continue
            for k in range(i + 1, j):
                if not visible[k]:
                    continue
                trial = min(distance[i, k], distance[k, j])
                if trial > score:
                    winner, score = (int(times[i]), int(times[k]), int(times[j])), trial
    return winner


def timeline(release, triplet):
    fixed = [release + offset for offset in prior.OFFSETS]
    end = fixed[-1]
    start = min(fixed[0], triplet[0])
    return sorted(set(range(start, end, 3)) | set(fixed) | set(triplet))


def checks():
    times = timeline(100, (51, 63, 83))
    assert max(np.diff(times)) <= 3 and {51, 63, 76, 83, 96, 118} <= set(times)
    camera = dict(world_xyz=[0., 0., 0.], world_rotation=np.eye(3).tolist(), fovy=60)
    state = np.zeros((110, 8))
    state[:, 2] = -.55
    state[47:73, 0] = np.linspace(0., .09, 26)
    state[73:, 0] = .09
    closed = np.ones(110, dtype=bool)
    closed[:44] = False
    winner = pose_triplet(100, state, closed, camera)
    assert winner and 48 <= winner[0] < winner[1] < winner[2] <= 96 and winner[2] - winner[0] <= 32
    assert not pose_triplet(100, np.tile(state[-1], (110, 1)), closed, camera)
    assert all(carried.self_test().values())
    return dict(dense_maximum_gap=3, moving_closed_pose_selects_frames=True, static_pose_excluded=True)


def check_tracks(row, times, triplet, frames, state, camera, fixture):
    release = row['release']
    indices = {t: i for i, t in enumerate(times)}
    required = [release + t for t in prior.OFFSETS]
    full = [carried.camera_in_grip(state[t], camera) for t in times]
    fovy = camera['fovy']
    centers = np.asarray([carried.pixels(np.zeros((1, 3)), c, fovy)[0][0] for c in full])
    selected = [indices[t] for t in triplet]
    fixed = [indices[t] for t in required]
    result = dict(episode=row['episode'], task=row['task'], anchor=row['anchor'], release=release,
                  geometry_frames=triplet, points=[], tracked=0, rigid=0, permuted_rigid=0, stable=0)
    if not ((centers[0] >= 0) & (centers[0] < 256)).all() or np.linalg.norm(centers[selected[2]] - centers[selected[0]]) < 4:
        return dict(result, reason='small_or_out_of_view_transport')
    mask = np.zeros_like(frames[times[0]])
    cv2.circle(mask, tuple(np.rint(centers[0]).astype(int)), 42, 255, -1)
    corners = cv2.goodFeaturesToTrack(frames[times[0]], 100, .012, 4, mask=mask)
    points = None if corners is None else prior.track_episode([frames[t] for t in times], corners)
    if points is None or points.shape[1] < 2:
        return dict(result, reason='too_few_complete_tracks')
    cams = [full[i] for i in selected]
    accepted, wrong, depths, errors = carried.rigid_grasp(points[selected], cams, fovy)
    stable = prior.settling_pixels(points[fixed], centers[fixed])
    result.update(tracked=points.shape[1], rigid=int(accepted.sum()), permuted_rigid=int(wrong.sum()), stable=int(stable.sum()))
    accepted &= stable
    geom, joints, tip, rotation = fixture
    for i, (origin, attitude) in enumerate(cams):
        geom.data.qpos[joints] = state[triplet[i], 6:8]
        geom.forward()
        camera_world = tip + rotation @ origin
        for j in np.flatnonzero(accepted):
            hand, _ = carried.block(geom.model._model, geom.data._data, camera_world, rotation @ attitude,
                                    fovy, (carried.SENSOR_CENTRE - points[selected[i], j]) / 128, depths[j, i])
            accepted[j] = hand is None or hand > depths[j, i] + .004
    result['points'] = [dict(current_px=points[fixed[0], j].tolist(), settled_px=points[fixed[-1], j].tolist(),
                             midpoint_error_px=float(errors[j])) for j in np.flatnonzero(accepted)]
    return dict(result, reason=None if result['points'] else 'no_stable_non_hand_tracks')


def summary(rows):
    good = [r for r in rows if len(r['points']) >= 2]
    return dict(eligible=len(rows), usable=len(good), usable_episodes=len({r['episode'] for r in good}),
                usable_by_task=dict(sorted(Counter(r['task'] for r in good).items())),
                reasons=dict(Counter(r['reason'] or 'some_tracks' for r in rows)),
                rigid=sum(r.get('rigid', 0) for r in rows), permuted_rigid=sum(r.get('permuted_rigid', 0) for r in rows))


def run():
    assert os.environ['MUJOCO_GL'] == 'disable' and not os.environ.get('CUDA_VISIBLE_DEVICES')
    cv2.setNumThreads(1)
    cameras = json.loads(carried.GEOMETRY.read_text())
    old = json.loads((ORIGINAL / 'completed.json').read_text())
    assert old['original_clean_only'] and not cameras['used_Plus']
    sources = [Path(__file__), Path(prior.__file__), Path(carried.__file__), carried.GEOMETRY,
               ROOT / 'dataset_split_v3.json', *(ORIGINAL / n for n in ('train.json', 'validation.json', 'completed.json'))]
    plan = dict(utc=now(), tests=checks(), arms=ARMS, same_locked_clean_windows=True, sources={str(p): sha(p) for p in sources})
    plan['identity_sha256'] = digest(plan)
    job = os.environ['SLURM_JOB_ID']
    out = BASE / f'CPU_{job}'
    out.mkdir()
    write(out / 'plan.json', plan)
    env, _ = carried.model_fixture()
    totals = {}
    try:
        sim = env.sim
        joints = carried.set_hand(sim)
        rotation = sim.data.body_xmat[sim.model.body_name2id('robot0_right_hand')].reshape(3, 3).copy()
        tip = sim.data.site_xpos[sim.model.site_name2id('gripper0_grip_site')].copy()
        fixture = (sim, joints, tip, rotation)
        for split in ('train', 'validation'):
            data = Windows(split)
            rows = json.loads((ORIGINAL / f'{split}.json').read_text())['rows']
            assert len(rows) == old['results'][split]['eligible']
            requested = defaultdict(list)
            for row in rows:
                assert row['split'] == split and row['anchor'] == row['release'] + prior.OFFSETS[0]
                requested[row['episode']].append(row)
            results = {arm: [] for arm in ARMS}
            for spec in data.episodes:
                episode = spec['episode_index']
                if episode not in requested:
                    continue
                state, actions = read_episode(data, spec)
                external = cameras['camera_calibration'][spec['instruction']]['geometry']['external']
                closed = actions[:, 6] < .5
                entries = []
                decode = set()
                for row in requested[episode]:
                    release = row['release']
                    fixed = tuple(release + off for off in prior.OFFSETS[:3])
                    selected = pose_triplet(release, state, closed, external)
                    for arm, triplet in zip(ARMS, (fixed, selected), strict=True):
                        times = timeline(release, triplet) if triplet else []
                        decode.update(times)
                        entries.append((arm, row, triplet, times))
                times = sorted(decode)
                frames = dict(zip(times, carried.external_frames(data, episode, times), strict=True))
                for arm, row, triplet, times in entries:
                    result = check_tracks(row, times, triplet, frames, state, external, fixture) if triplet else {
                        **{k: row[k] for k in ('episode', 'task', 'anchor', 'release')}, 'points': [], 'reason': 'no_pose_triplet'}
                    results[arm].append(result)
            keys = {(row['episode'], row['release']) for row in rows}
            assert all({(r['episode'], r['release']) for r in group} == keys and len(group) == len(rows) for group in results.values())
            totals[split] = {arm: summary(group) for arm, group in results.items()}
            write(out / f'{split}.json', dict(metrics=totals[split], rows=results))
            print(split, totals[split], flush=True)
    finally:
        env.close()
    write(out / 'completed.json', dict(utc=now(), job=job, plan=plan['identity_sha256'], results=totals,
                                      clean_only=True, training_updates=0, new_rollouts=0))


if __name__ == '__main__':
    run()
