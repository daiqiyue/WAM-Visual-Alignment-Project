"""Find original clean image tracks that follow a demonstrated rigid grasp."""

from collections import Counter
import json
import os
from pathlib import Path

import av
import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from v6.data import Windows
from v33.common import ROOT, digest, now, sha, write
from v128_clean_motion_prior.retrieval import read_episode
from v141_clean_carry_targets.pose_probe import LABEL
from v142_projected_grasp.hand_visibility import block, model_fixture, set_hand
from v153_clean_stereo_tracks.geometry import GEOMETRY, SENSOR_CENTRE, forward_backward, pixels, triangulate


BASE = Path(__file__).resolve().parent
MARKERS = GEOMETRY.parent / 'RGB_7196271' / 'marker_axes.json'
OFFSETS = (-8, 0, 4, 10, 16)


def external_frames(data, episode, times):
    path = data.root / 'videos/chunk-000/observation.images.image' / f'episode_{episode:06d}.mp4'
    output = {}
    with av.open(str(path)) as container:
        assert round(float(container.streams.video[0].average_rate)) == 20
        for i, frame in enumerate(container.decode(video=0)):
            if i in times:
                rgb = frame.to_ndarray(format='rgb24')
                assert rgb.shape == (256, 256, 3)
                output[i] = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            if i == times[-1]:
                break
    assert set(output) == set(times)
    return [output[i] for i in times]


def camera_in_grip(state, external):
    rotate = Rotation.from_rotvec(state[3:6]).as_matrix()
    return rotate.T @ (np.asarray(external['world_xyz']) - state[:3]), rotate.T @ np.asarray(external['world_rotation'])


def rigid_grasp(points, cameras, fovy):
    first, middle, last = points
    fit, parallax, positive = triangulate(first, last, cameras[0], cameras[2], fovy)
    projected = [pixels(fit, camera, fovy) for camera in cameras]
    errors = [np.linalg.norm(pred - actual, axis=-1) for (pred, _), actual in zip(projected, points, strict=True)]
    depths = np.stack([r[1] for r in projected], axis=1)
    fit_error = np.maximum(errors[0], errors[2])
    from_grip = np.linalg.norm(fit, axis=1)
    distance = np.linalg.norm(first - last, axis=1)
    allowed = positive & (parallax >= .005) & (from_grip >= .010) & (from_grip <= .085) & (distance >= 4)
    allowed &= (depths > .04).all(axis=1) & (fit_error <= 1.5)
    stationary_mid_error = np.linalg.norm(first - middle, axis=1)
    accepted = allowed & (errors[1] <= 2.) & (stationary_mid_error >= errors[1] + 1.5)
    wrong_middle = np.linalg.norm(projected[1][0] - np.roll(middle, 1, axis=0), axis=1)
    wrong = allowed & (wrong_middle <= 2.) & (stationary_mid_error >= wrong_middle + 1.5)
    return accepted, wrong, depths, errors[1]


def self_test():
    ext = dict(world_xyz=[0., 0., 0.], world_rotation=np.eye(3).tolist())
    states = np.zeros((3, 8))
    states[:, :3] = [[0., 0., -.55], [.025, 0., -.54], [.055, 0., -.52]]
    cams = [camera_in_grip(s, ext) for s in states]
    hand_points = np.array([[.028, .028, 0.], [-.023, -.029, 0.], [.004, -.025, .02]])
    observed = [pixels(hand_points, c, 60)[0] for c in cams]
    accepted, wrong, _, residual = rigid_grasp(observed, cams, 60)
    assert accepted.all() and not wrong.any() and residual.max() < 1e-8
    assert not rigid_grasp([observed[0]] * 3, cams, 60)[0].any()
    return dict(known_carried_points_pass=True, stationary_points_fail=True, wrong_midpoints_fail=True)


def three_tracks(frames, candidates):
    middle, valid = forward_backward(frames[2], frames[3], candidates)
    last, both = forward_backward(frames[3], frames[4], middle[valid])
    return [p[both] for p in (candidates[valid], middle[valid], last)]


def inspect(data, spec, row, external, fixture):
    episode, close = row['episode'], row['close_step']
    state, acts = read_episode(data, spec)
    frames = [close + t for t in OFFSETS]
    assert 0 <= frames[0] == row['anchor'] < frames[-1] < len(state)
    assert (acts[close:frames[-1] + 1, 6] < .5).all()
    frame_state = state[frames]
    cams = [camera_in_grip(s, external) for s in frame_state[2:]]
    fovy = external['fovy']
    centers = [pixels(np.zeros((1, 3)), camera, fovy)[0][0] for camera in cams]
    result = dict(split=data.split, episode=episode, task=row['task'], anchor=frames[0], close=close,
                  carry_center_displacement_px=float(np.linalg.norm(centers[-1] - centers[0])))
    if result['carry_center_displacement_px'] < 4 or not ((centers[0] >= 0) & (centers[0] < 256)).all():
        return dict(result, reason='small_or_out_of_view_grip_displacement', points=[])
    images = external_frames(data, episode, frames)
    region = np.zeros_like(images[2])
    cv2.circle(region, tuple(np.rint(centers[0]).astype(int)), 42, 255, -1)
    candidates = cv2.goodFeaturesToTrack(images[2], 100, .012, 4, mask=region)
    if candidates is None:
        return dict(result, reason='no_trackable_points', points=[])
    indices = three_tracks(images, candidates)
    if len(indices[0]) < 2:
        return dict(result, reason='too_few_tracks', points=[])
    matched = [x[:, 0] for x in indices]
    accept, wrong, depths, errors = rigid_grasp(matched, cams, fovy)
    geom, joints, tip, rotate = fixture
    visible = accept.copy()
    for i, (origin, attitude) in enumerate(cams):
        geom.data.qpos[joints] = frame_state[i + 2, 6:8]
        geom.forward()
        camera_world = tip + rotate @ origin
        for k in np.flatnonzero(visible):
            hand, _ = block(geom.model._model, geom.data._data, camera_world, rotate @ attitude,
                            fovy, (SENSOR_CENTRE - matched[i][k]) / 128, depths[k, i])
            visible[k] = hand is None or hand > depths[k, i] + .004
    at_close, close_ok = forward_backward(images[2], images[1], indices[0])
    at_anchor, anchor_ok = forward_backward(images[1], images[0], at_close[close_ok])
    valid_close = np.flatnonzero(close_ok)[anchor_ok]
    tracked_early = at_anchor[anchor_ok, 0]
    still = np.linalg.norm(at_close[valid_close, 0] - tracked_early, axis=1) <= 3
    keep = visible[valid_close] & still
    points = [dict(anchor_px=y.tolist(), carry_start_px=matched[0][k].tolist(), midpoint_error_px=float(errors[k]))
              for k, y in zip(valid_close[keep], tracked_early[keep], strict=True)]
    return dict(result, reason=None if points else 'no_accepted_approach_points', points=points,
                tracked=len(matched[0]), rigid_midpoint=int(accept.sum()), permuted_midpoint=int(wrong.sum()),
                hand_clear=int(visible.sum()), tracked_back_and_still=int(keep.sum()))


def run():
    assert os.environ['MUJOCO_GL'] == 'disable' and not os.environ.get('CUDA_VISIBLE_DEVICES')
    cv2.setNumThreads(1)
    label, cameras, markers = [json.loads(path.read_text()) for path in (LABEL, GEOMETRY, MARKERS)]
    assert label['clean_only'] and not label['Plus_data_read'] and not cameras['used_Plus']
    assert markers['policy']['signs'] == [-1, -1] and any(x['camera'] == 'agentview' for x in markers['rows'])
    schedule = {}
    for split, events in label['per_event'].items():
        earliest = {}
        for row in sorted(events, key=lambda r: (r['episode'], r['close_step'])):
            if row['large_lift_and_retained_aperture']:
                earliest.setdefault(row['episode'], row)
        schedule[split] = list(earliest.values())
    assert set(schedule) == {'train', 'validation'}
    assert not {r['episode'] for r in schedule['train']} & {r['episode'] for r in schedule['validation']}
    files = (Path(__file__), LABEL, GEOMETRY, MARKERS, ROOT / 'dataset_split_v3.json')
    plan = dict(utc=now(), offsets=OFFSETS, self_test=self_test(),
                cases={s: [(r['episode'], r['anchor']) for r in rows] for s, rows in schedule.items()},
                original_clean_only=True, source_sha256={str(path): sha(path) for path in files})
    plan['identity_sha256'] = digest(plan)
    job = os.environ['SLURM_JOB_ID']
    out = BASE / f'CPU_{job}'
    out.mkdir()
    write(out / 'plan.json', plan)
    env, _ = model_fixture()
    stats, all_rows = {}, {}
    try:
        sim = env.sim
        joints = set_hand(sim)
        rotate = sim.data.body_xmat[sim.model.body_name2id('robot0_right_hand')].reshape(3, 3).copy()
        tip = sim.data.site_xpos[sim.model.site_name2id('gripper0_grip_site')].copy()
        for split, scheduled in schedule.items():
            data = Windows(split)
            episodes = {r['episode_index']: r for r in data.episodes}
            rows = []
            for row in scheduled:
                spec = episodes[row['episode']]
                external = cameras['camera_calibration'][spec['instruction']]['geometry']['external']
                rows.append(inspect(data, spec, row, external, (sim, joints, tip, rotate)))
                if len(rows) % 25 == 0:
                    print(split, len(rows), sum(bool(r['points']) for r in rows), flush=True)
            counts = Counter(r['task'] for r in rows if r['points'])
            stats[split] = dict(eligible_episodes=len(rows), labelled_episodes=sum(counts.values()),
                                counts_by_task=dict(sorted(counts.items())), points=sum(len(r['points']) for r in rows),
                                rigid=sum(r.get('rigid_midpoint', 0) for r in rows),
                                permuted=sum(r.get('permuted_midpoint', 0) for r in rows))
            all_rows[split] = rows
    finally:
        env.close()
    write(out / 'completed.json', dict(utc=now(), job=job, plan=plan['identity_sha256'], stats=stats, rows=all_rows,
          known_robot_hand_filtered=True, ground_truth_object_identity_available=False,
          original_clean_only=True, new_policy_updates=0, new_rollouts=0))
    print(stats, flush=True)


if __name__ == '__main__':
    run()
