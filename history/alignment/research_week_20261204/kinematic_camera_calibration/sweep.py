"""Measure calibration transfer using original clean kinematics and ideal correspondences."""

from collections import defaultdict
from pathlib import Path
import os
import sys

import numpy as np
from scipy.spatial.transform import Rotation

from research_week_20261204.camera_geometry_gate.qualify import read, sha, write
from research_week_20261204.placement_pose_retrieval import experiment as prior

from .geometry import Gripper


HERE = Path(__file__).resolve().parent
CALIBRATION = prior.WEEK.parent / 'v142_projected_grasp/completed.json'
GRIPPER_XML = prior.WEEK.parents[1] / 'phase1/envs/models/lib/python3.10/site-packages/robosuite/models/assets/grippers/panda_gripper.xml'
CHANGES = dict(identity=np.zeros(6), pose_a=np.array([.025, 0., -.015, 0., .070, 0.]),
               pose_b=np.array([-.015, .020, 0., -.060, .025, .060]))
TIME = np.array([0, 8, 16, 24, 32])
SIGMAS = (0., 1., 2.)
STEPS = np.array([.03, .03, .03, .08, .08, .08])
METHODS = ('nominal', 'translation', 'similarity', 'camera_pose')
LOCK = HERE / 'geometry_lock.json'


def project(camera, points, params):
    center = np.asarray(camera['world_xyz'])
    rotation = np.asarray(camera['world_rotation'])
    moved = center + rotation @ params[:3]
    turned = rotation @ Rotation.from_rotvec(np.asarray(params[3:])).as_matrix()
    local = (points - moved) @ turned
    depth = -local[:, 2]
    with np.errstate(divide='ignore', invalid='ignore'):
        image = 64. + (64. / np.tan(np.deg2rad(camera['fovy']) / 2.)) * local[:, :2] / depth[:, None]
    return image, depth


def in_frame(pixels, depth):
    return (depth > 0) & ((pixels >= 2.) & (pixels < 126.)).all(axis=1)


def regularized(matrix, target, prior):
    n = matrix.shape[1]
    augmented = np.vstack([matrix, np.eye(n) * np.asarray(prior)])
    return np.linalg.lstsq(augmented, np.r_[target, np.zeros(n)], rcond=None)[0]


def derivatives(camera, world):
    columns = []
    for step in np.diag(STEPS * .001):
        plus = project(camera, world, step)[0]
        minus = project(camera, world, -step)[0]
        columns.append(((plus - minus) / .002).reshape(-1))
    return np.stack(columns, axis=1)


def image_basis(pixels):
    x, y = ((pixels - 64.) / 32.).T
    result = np.zeros((2*len(x), 4))
    result[::2, 0], result[1::2, 1] = 1., 1.
    result[::2, 2], result[1::2, 2] = x, y
    result[::2, 3], result[1::2, 3] = -y, x
    return result


def predict(camera, robot_world, observed, scene_world):
    prior = project(camera, scene_world, CHANGES['identity'])[0]
    if not len(observed):
        return np.repeat(prior[None], len(METHODS), axis=0)
    robot_nominal = project(camera, robot_world, CHANGES['identity'])[0]
    displacement = observed - robot_nominal
    translation = prior + displacement.mean(axis=0)
    similarity = regularized(image_basis(robot_nominal), displacement.reshape(-1), [.05, .05, .7, .7])
    similarity = prior + (image_basis(prior) @ similarity).reshape(-1, 2)
    estimate = regularized(derivatives(camera, robot_world), displacement.reshape(-1), np.ones(6))
    camera_pose = project(camera, scene_world, STEPS * estimate)[0]
    return np.stack([prior, translation, similarity, camera_pose])


def fixture():
    camera = dict(world_xyz=[0., 0., 0.], world_rotation=np.eye(3).tolist(), fovy=46.)
    world = np.array([[-.2, 0, -.9], [.2, 0, -.95], [-.1, .1, -.85], [.1, .13, -.82]])
    old, depth = project(camera, world, CHANGES['identity'])
    assert in_frame(old, depth).all()
    pure = predict(camera, world, old + [4., -3.], world)
    np.testing.assert_allclose(pure[1], old + [4., -3.])
    target = project(camera, world, CHANGES['pose_a'])[0]
    fit = predict(camera, world, target, world)
    assert np.linalg.norm(fit[-1] - target) < np.linalg.norm(old - target)
    np.testing.assert_array_equal(predict(camera, world[:0], old[:0], world), np.repeat(old[None], 4, axis=0))


def freeze():
    fixture()
    partition, terms = read(prior.MANIFEST), read(CALIBRATION)
    assert partition['original_clean_only'] and partition['plus_rows'] == 0 and terms['used_Plus'] is False
    assert sum(len(spec['train']) for spec in partition['tasks'].values()) == 308
    files = [Path(__file__), HERE / 'geometry.py', HERE / 'protocol.md', HERE / 'SWEEP.sbatch', prior.MANIFEST,
             CALIBRATION, GRIPPER_XML]
    for task, spec in partition['tasks'].items():
        folder = prior.LIBRARY / f'task_{task}'
        receipt = read(folder / 'verified.json')
        assert spec['instruction'] in terms['camera_calibration']
        assert sorted(receipt['train_ids']) == sorted(spec['train']) and sorted(receipt['val_ids']) == sorted(spec['validation'])
        assert sha(folder / 'library.npz') == receipt['bank']
        files.extend((folder / 'library.npz', folder / 'verified.json'))
    write(LOCK, dict(sources={str(path): sha(path) for path in files}, generic_camera_changes={k: v.tolist() for k, v in CHANGES.items()},
                     expected_clean_episodes=308, plus_inputs=0, image_resolution=128, noise_sigmas_px=list(SIGMAS)))
    print('Locked 308 original clean tracks and three generic camera conditions', flush=True)


def simulator_check(gripper, calibrations):
    from research_week_20261204.scene_visual.validate import labels
    from v142_projected_grasp.camera_geometry import LIBERO

    sys.path.insert(0, str(LIBERO))
    os.environ['LIBERO_CONFIG_PATH'] = str(labels.ROOT / 'phase1/configs/libero')
    from libero.libero.envs.env_wrapper import ControlEnv

    checks = []
    for record in calibrations.values():
        env = ControlEnv(record['bddl_path'], has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False)
        try:
            env.seed(142)
            obs = env.reset()
            quat = Rotation.from_quat(obs['robot0_eef_quat']).as_rotvec()
            hand = np.r_[obs['robot0_eef_pos'], quat, obs['robot0_gripper_qpos']]
            ideal = gripper.world_points(hand)
            sim = env.sim
            ids = [sim.model.geom_name2id('gripper0_' + suffix)
                   for suffix in ('finger1_pad_collision', 'finger2_pad_collision')]
            flange = sim.data.get_site_xpos('gripper0_ft_frame')
            actual = np.vstack([obs['robot0_eef_pos'], flange, sim.data.geom_xpos[ids]])
            distance = np.linalg.norm(ideal - actual, axis=1)
            assert distance.max() < 1e-6, (record['bddl_path'], distance.tolist())
            checks.append(dict(bddl=record['bddl_path'], absolute_errors_m=distance.tolist()))
        finally:
            env.close()
    return checks


def score(camera, wrist, command, scene, model, episode):
    anchors = np.stack([model.world_points(wrist[k]) for k in TIME])
    chosen = np.array([not np.any(command[:k, 6] > 0) for k in TIME])
    old, old_depth = project(camera, anchors.reshape(-1, 3), CHANGES['identity'])
    visible_nominal = in_frame(old, old_depth).reshape(anchors.shape[:2])
    out = []
    for perturbation, params in CHANGES.items():
        truth, depth = project(camera, scene, params)
        old, old_depth = project(camera, scene, CHANGES['identity'])
        valid_scene = in_frame(truth, depth) & in_frame(old, old_depth)
        if not valid_scene.any():
            continue
        scene_in_scope, goal = scene[valid_scene], truth[valid_scene]
        location, depth = project(camera, anchors.reshape(-1, 3), params)
        good = visible_nominal & in_frame(location, depth).reshape(anchors.shape[:2])
        for noise in SIGMAS:
            # The same fixed draw is reused for each model, prefix and landmark subset.
            rng = np.random.default_rng(20261206 + episode)
            pixels = location.reshape(*anchors.shape[:2], 2) + rng.normal(size=(*anchors.shape[:2], 2)) * noise
            for horizon in (0, 16, 32):
                for kind in ('grip_site', 'gripper'):
                    mask = good & (chosen & (TIME <= horizon))[:, None]
                    if kind == 'grip_site':
                        mask[:, 1:] = False
                    predicted = predict(camera, anchors[mask], pixels[mask], scene_in_scope)
                    measured = np.linalg.norm(predicted - goal[None], axis=2).mean(axis=1)
                    assert np.isfinite(measured).all()
                    out.append(dict(episode=episode, camera_change=perturbation, noise_px=noise, horizon=horizon, landmarks=kind,
                                    anchor_count=int(mask.sum()), scene_landmarks=int(valid_scene.sum()), errors_px=measured.tolist()))
    return out


def run(output):
    from simulator_logging import prepare_simulator_logging

    assert os.environ['CUDA_VISIBLE_DEVICES'] == ''
    plan = read(LOCK)
    assert all(sha(Path(path)) == value for path, value in plan['sources'].items())
    fixture()
    partition = read(prior.MANIFEST)
    calibrations = read(CALIBRATION)['camera_calibration']
    model = Gripper(GRIPPER_XML)
    output.mkdir()
    prepare_simulator_logging(output)
    checks = simulator_check(model, calibrations)
    print('Kinematic validation passed at all', len(checks), 'simulator resets', flush=True)
    scores = []
    for task, spec in partition['tasks'].items():
        file = prior.LIBRARY / f'task_{task}/library.npz'
        camera = calibrations[spec['instruction']]['geometry']['external']
        with np.load(file, allow_pickle=False) as original:
            for e in spec['train']:
                points, wrist, command = (original[f'e{e}_{suffix}'] for suffix in ('points', 'pose', 'cmd'))
                assert len(command) > TIME[-1] and len(command) == len(wrist)
                scores.extend(dict(task=int(task), **r) for r in score(camera, wrist, command, points, model, e))
        print('Kinematic camera data', task, len(spec['train']), flush=True)
    assert len({row['episode'] for row in scores}) == plan['expected_clean_episodes']
    by_condition = defaultdict(list)
    for row in scores:
        key = tuple(row[field] for field in ('camera_change', 'noise_px', 'horizon', 'landmarks'))
        by_condition[key].append(row)
    summary = []
    for key, group in sorted(by_condition.items()):
        x = np.array([row['errors_px'] for row in group])
        summary.append(dict(camera_change=key[0], noise_px=key[1], horizon=key[2], landmarks=key[3], episodes=len(group),
                            anchor_count_median=float(np.median([row['anchor_count'] for row in group])),
                            average_px=dict(zip(METHODS, np.mean(x, axis=0).tolist(), strict=True)),
                            median_px=dict(zip(METHODS, np.median(x, axis=0).tolist(), strict=True)),
                            q90_px=dict(zip(METHODS, np.quantile(x, .9, axis=0).tolist(), strict=True)),
                            improve_px=dict(zip(METHODS, np.sum(x < x[:, :1]-1e-8, axis=0).tolist(), strict=True))))
    write(output / 'verified.json', dict(lock=sha(LOCK), kinematics=checks, summary=summary,
                                          rows=scores, training_episodes=plan['expected_clean_episodes'],
                                          plus_inputs=0, optimizer_updates=0, new_policy_rollouts=0))
    print('Measured', len(scores), 'episode conditions with', len(checks), 'verified kinematic fixtures', flush=True)


if __name__ == '__main__':
    if sys.argv[1] == 'freeze':
        freeze()
    else:
        assert sys.argv[1] == 'run'
        run(HERE / f"CPU_{os.environ['SLURM_JOB_ID']}")
