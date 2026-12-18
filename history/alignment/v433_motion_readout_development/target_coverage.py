"""Relate frozen motion cues to archived object locations at the same time."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import os
import sys

import numpy as np

from simulator_logging import prepare_simulator_logging
from v142_projected_grasp.camera_geometry import project


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MOTION = ROOT / 'v432_causal_motion_attention/verified.json'
REPLAY = ROOT / 'v415_visual_recovery_bound/plan.json'
PHYSICS = ROOT / 'v208_query_free_background_mechanics/all_goal_subjects_20261122.json'
CALIBRATION = ROOT / 'v142_projected_grasp/completed.json'
AXES = ROOT / 'v142_projected_grasp/RGB_7196271/completed.json'
VENDOR = ROOT / 'vendor/LIBERO-plus'
GRID, IMAGE_SIZE = 14, 256


def read(path, digest=None):
    data = Path(path).read_bytes()
    assert digest is None or sha256(data).hexdigest() == digest, path
    return json.loads(data)


def verify_cameras(cases, calibration):
    sys.path.insert(0, str(VENDOR))
    os.environ['LIBERO_CONFIG_PATH'] = str(ROOT / 'configs/libero_plus')
    prepare_simulator_logging(HERE / 'target_coverage_cpu')
    from libero.libero.envs import env_wrapper

    assert Path(env_wrapper.__file__).is_relative_to(VENDOR)
    variants = {}
    for case in cases.values():
        path = case['plus_bddl']
        reference = read(case['case']['canonical_start_reference'])['instruction']
        if path in variants:
            assert variants[path]['instruction'] == reference
            continue
        expected = calibration[reference]['geometry']['external']
        env = env_wrapper.ControlEnv(path, has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False)
        try:
            assert not env.noise
            index = env.sim.model.camera_name2id('agentview')
            model, data = env.sim.model, env.sim.data
            assert model.cam_mode[index] == model.cam_bodyid[index] == 0
            position = data.cam_xpos[index].copy()
            rotation = data.cam_xmat[index].reshape(3, 3).copy()
            np.testing.assert_allclose(rotation.T @ rotation, np.eye(3), atol=1e-10, rtol=0)
            actual = dict(world_xyz=position.tolist(), world_rotation=rotation.tolist(), fovy=float(model.cam_fovy[index]))
            delta = {key: float(np.max(np.abs(np.asarray(value) - expected[key]))) for key, value in actual.items()}
        finally:
            env.close()
        variants[path] = dict(instruction=reference, camera=actual, clean_calibration_abs_delta=delta,
                              bddl_sha256=sha256(Path(path).read_bytes()).hexdigest())
        print('EXTERIOR_CALIBRATION', Path(path).name, flush=True)
    return variants


def point(xyz, camera):
    visible, norm, _ = project(np.asarray(xyz), np.asarray(camera['world_xyz']),
                              np.asarray(camera['world_rotation']), camera['fovy'])
    return visible, (1 - np.asarray(norm)) * (IMAGE_SIZE / 2) - 0.5 if norm is not None else None


def support(weights, pixel):
    col, row = np.clip(np.floor((pixel + 0.5) * GRID / IMAGE_SIZE).astype(int), 0, GRID - 1)
    nearby = weights[max(row - 1, 0):row + 2, max(col - 1, 0):col + 2]
    return dict(positive_center=bool(weights[row, col] > 0), positive_nearby=bool(np.any(nearby > 0)),
                mean_nearby=float(nearby.mean()), mass_nearby=float(nearby.sum() / weights.sum()) if weights.any() else None)


def summarize(rows):
    visible = [r for r in rows if r['in_view']]
    active = [r for r in visible if r['active_cells']]
    out = Counter(cases=len(rows), in_view=len(visible), active_in_view=len(active))
    out['movement_over_one_pixel'] = sum(r['projected_body_center_travel_px'] >= 1 for r in active)
    for key in ('positive_center', 'positive_nearby'):
        for arm in ('real', 'shifted'):
            out[f'{arm}_{key}'] = sum(r[arm][key] for r in active)
    out['real_nearby_weight_higher'] = sum(r['real']['mean_nearby'] > r['shifted']['mean_nearby'] for r in active)
    out['shifted_nearby_weight_higher'] = sum(r['shifted']['mean_nearby'] > r['real']['mean_nearby'] for r in active)
    return dict(counts=out, median_travel_px=float(np.median([r['projected_body_center_travel_px'] for r in active])) if active else None)


def run():
    audited = read(MOTION)
    packets = [read(path, digest) for path, digest in audited['sources'].items()]
    measured = {(r['case'], r['step']): r for p in packets for r in p['rows']}
    assert len(measured) == len(audited['rows']) == 48
    cases = read(REPLAY)['cases']
    reference = {r['case']: r for r in read(PHYSICS)['rows']}
    axes = read(AXES)['raw_and_policy_axis_signs']
    assert axes == {'raw': [1, 1], 'policy': [-1, -1]}
    variants = verify_cameras(cases, read(CALIBRATION)['camera_calibration'])
    traces = {}
    rows = []
    for audited_row in audited['rows']:
        case, step = audited_row['case'], audited_row['step']
        record = cases[case]
        old = reference[case]
        if case not in traces:
            trace = old['background']['v184']
            assert not trace['success'] and trace['steps'] == len(np.load(record['actions'], allow_pickle=False))
            traces[case] = read(trace['trace'], trace['trace_sha256'])
        observed = traces[case]
        name = old['clean_first']
        obj = observed['subjects'].index(name)
        assert observed['movable'][obj]
        camera = variants[record['plus_bddl']]['camera']
        values = measured[case, step]
        motion = np.asarray(values['weights'])
        assert motion.shape == (GRID, GRID) and np.count_nonzero(motion) == audited_row['active_cells']
        visible, pixel = point(observed['samples'][step][2][obj], camera)
        _, previous = point(observed['samples'][values['past_step']][2][obj], camera)
        row = dict(case=case, step=step, object=name, in_view=bool(visible), active_cells=audited_row['active_cells'])
        if visible:
            assert previous is not None
            row.update(projected_center_xy_px=pixel.tolist(),
                       projected_body_center_travel_px=float(np.linalg.norm(pixel - previous)),
                       real=support(motion, pixel), shifted=support(np.roll(motion, (7, 7), axis=(0, 1)), pixel))
        rows.append(row)
    summaries = {step: summarize([r for r in rows if r['step'] == step]) for step in (64, 192)}
    result = dict(summary=summaries, rows=rows, verified_cameras=variants,
                  sources={str(p): sha256(p.read_bytes()).hexdigest() for p in (MOTION, REPLAY, PHYSICS, CALIBRATION, AXES)},
                  scope='Projected body origin of reference clean first movable goal subject; not a visibility mask. '
                        'Retrospective Plus diagnostic only; no fitting, no new optimizer updates or rollout scores.')
    with (HERE / 'target_coverage.json').open('x') as output:
        json.dump(result, output, indent=2)
        output.write('\n')
    print('MOTION_TARGET_COVERAGE', summaries, flush=True)


if __name__ == '__main__':
    run()
