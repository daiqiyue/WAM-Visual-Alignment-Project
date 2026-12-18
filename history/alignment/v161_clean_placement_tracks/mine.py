"""Find original clean object tracks spanning transport and a stable release."""

from collections import Counter
import json
import os
from pathlib import Path

import cv2
import numpy as np

from v6.data import Windows
from v33.common import ROOT, digest, now, sha, write
from v128_clean_motion_prior.retrieval import read_episode
from v137_event_waypoint.mine import transitions
from v157_clean_carried_regions import mine as carried


BASE = Path(__file__).resolve().parent
OFFSETS = (-24, -14, -4, 6, 12, 18)


def releases(state, actions):
    closed = actions[:, 6] < .5
    for release in transitions(actions):
        start, stop = release + OFFSETS[0], release + OFFSETS[-1]
        if start < 0 or stop >= len(closed):
            continue
        if not closed[start:release].all() or closed[release:stop + 1].any():
            continue
        retreat = np.linalg.norm(state[stop, :3] - state[release, :3])
        if retreat >= .025:
            yield int(release)


def settling_pixels(points, grip_centers):
    before, settled, middle, last = points[2:]
    stable = (np.linalg.norm(middle - settled, axis=-1) <= 2.)
    stable &= np.linalg.norm(last - settled, axis=-1) <= 2.
    stable &= np.linalg.norm(settled - before, axis=-1) <= 24.
    stable &= np.linalg.norm(last - grip_centers[-1], axis=-1) >= 8.
    return stable & (np.linalg.norm(grip_centers[-1] - grip_centers[3]) >= 6.)


def checks():
    state = np.zeros((70, 8))
    action = np.ones((70, 7))
    action[4:42, 6] = 0
    state[60, 0] = .04
    assert list(releases(state, action)) == [42]
    action[50:55, 6] = 0
    assert list(releases(state, action)) == []
    centers = np.zeros((6, 2))
    centers[-1] = [32., 0.]
    tracks = np.zeros((6, 2, 2))
    tracks[:, :, 0] = [[-8, -8], [-5, -5], [-2, -2], [0, 0], [1, 16], [1, 32]]
    assert settling_pixels(tracks, centers).tolist() == [True, False]
    assert not settling_pixels(tracks, np.zeros_like(centers)).any()
    assert all(carried.self_test().values())
    return dict(sustained_release_only=True, incomplete_retreat_excluded=True,
                following_hand_excluded=True, rigid_track_math_checked=True)


def track_episode(frames, start):
    tracked = [start]
    for left, right in zip(frames[:-1], frames[1:], strict=True):
        end, valid = carried.forward_backward(left, right, tracked[-1])
        tracked = [p[valid] for p in tracked] + [end[valid]]
        if len(tracked[-1]) == 0:
            return None
    return np.stack(tracked)[:, :, 0]


def inspect(row, states, images, camera, fixture):
    cams = [carried.camera_in_grip(s, camera) for s in states]
    fovy = camera['fovy']
    centers = np.stack([carried.pixels(np.zeros((1, 3)), c, fovy)[0][0] for c in cams])
    row.update(anchor_grip_px=centers[0].tolist(), points=[])
    if not ((0 <= centers[0]) & (centers[0] < 256)).all() or np.linalg.norm(centers[2] - centers[0]) < 4:
        return dict(row, reason='small_or_out_of_view_transport')
    mask = np.zeros_like(images[0])
    cv2.circle(mask, tuple(np.rint(centers[0]).astype(int)), 42, 255, -1)
    corners = cv2.goodFeaturesToTrack(images[0], 100, .012, 4, mask=mask)
    if corners is None:
        return dict(row, reason='no_corners')
    points = track_episode(images, corners)
    if points is None or points.shape[1] < 2:
        return dict(row, reason='too_few_complete_tracks')
    rigid, _, depths, errors = carried.rigid_grasp(points[:3], cams[:3], fovy)
    stable = settling_pixels(points, centers)
    geom, joints, tip, rotation = fixture
    accepted = rigid & stable
    for i, (origin, attitude) in enumerate(cams[:3]):
        geom.data.qpos[joints] = states[i, 6:8]
        geom.forward()
        camera_world = tip + rotation @ origin
        for j in np.flatnonzero(accepted):
            hand, _ = carried.block(geom.model._model, geom.data._data, camera_world, rotation @ attitude,
                                    fovy, (carried.SENSOR_CENTRE - points[i, j]) / 128, depths[j, i])
            accepted[j] = hand is None or hand > depths[j, i] + .004
    row.update(tracked=points.shape[1], rigid=int(rigid.sum()), stable=int(stable.sum()),
               points=[dict(current_px=points[0, j].tolist(), settled_px=points[-1, j].tolist(),
                            midpoint_error_px=float(errors[j])) for j in np.flatnonzero(accepted)])
    return dict(row, reason=None if row['points'] else 'no_stable_non_hand_tracks')


def summarize(rows):
    usable = [r for r in rows if len(r['points']) >= 2]
    return dict(eligible=len(rows), usable=len(usable), episodes=len({r['episode'] for r in usable}),
                tasks=dict(sorted(Counter(r['task'] for r in usable).items())),
                reasons=dict(Counter(r['reason'] or 'some_tracks' for r in rows)),
                accepted_points=sum(len(r['points']) for r in rows))


def run():
    assert os.environ['MUJOCO_GL'] == 'disable' and not os.environ.get('CUDA_VISIBLE_DEVICES')
    cv2.setNumThreads(1)
    cams = json.loads(carried.GEOMETRY.read_text())
    assert not cams['used_Plus']
    datasets = {split: Windows(split) for split in ('train', 'validation')}
    episodes = [{r['episode_index'] for r in dataset.episodes} for dataset in datasets.values()]
    assert [len(s) for s in episodes] == [308, 71] and not episodes[0] & episodes[1]
    evidence = [Path(__file__), Path(carried.__file__), carried.GEOMETRY, ROOT / 'dataset_split_v3.json']
    plan = dict(utc=now(), offsets=OFFSETS, selection='all sustained clean release events with measured retreat',
                tests=checks(), original_clean_only=True, sources={str(p): sha(p) for p in evidence})
    plan['identity_sha256'] = digest(plan)
    job = os.environ['SLURM_JOB_ID']
    out = BASE / f'CPU_{job}'
    out.mkdir()
    write(out / 'plan.json', plan)
    env, _ = carried.model_fixture()
    results = {}
    try:
        sim = env.sim
        joints = carried.set_hand(sim)
        rotation = sim.data.body_xmat[sim.model.body_name2id('robot0_right_hand')].reshape(3, 3).copy()
        tip = sim.data.site_xpos[sim.model.site_name2id('gripper0_grip_site')].copy()
        for split, dataset in datasets.items():
            rows = []
            for i, episode in enumerate(dataset.episodes, start=1):
                state, actions = read_episode(dataset, episode)
                windows = [[t + offset for offset in OFFSETS] for t in releases(state, actions)]
                if windows:
                    times = sorted({t for window in windows for t in window})
                    frames = dict(zip(times, carried.external_frames(dataset, episode['episode_index'], times), strict=True))
                    camera = cams['camera_calibration'][episode['instruction']]['geometry']['external']
                    for window in windows:
                        row = dict(split=split, episode=episode['episode_index'], task=episode['task_index'],
                                   anchor=window[0], release=window[0] - OFFSETS[0])
                        rows.append(inspect(row, state[window], [frames[t] for t in window], camera, (sim, joints, tip, rotation)))
                if i % 40 == 0:
                    print(split, i, summarize(rows), flush=True)
            assert len({(r['episode'], r['anchor']) for r in rows}) == len(rows)
            results[split] = dict(summary=summarize(rows), rows=rows)
            write(out / f'{split}.json', results[split])
            print(split, results[split]['summary'], flush=True)
    finally:
        env.close()
    write(out / 'completed.json', dict(utc=now(), job=job, plan=plan['identity_sha256'],
                                      results={k: v['summary'] for k, v in results.items()}, original_clean_only=True,
                                      future_for_offline_label_only=True, ground_truth_object_identity=False,
                                      policy_updates=0, new_rollouts=0))


if __name__ == '__main__':
    run()
