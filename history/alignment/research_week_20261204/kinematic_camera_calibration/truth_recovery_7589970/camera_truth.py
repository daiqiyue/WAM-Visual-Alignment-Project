"""Independently reconstruct camera projections at the archived dev starts."""

from argparse import ArgumentParser
from pathlib import Path
import json
import os
import random
import sys

import numpy as np
from scipy.spatial.transform import Rotation

from research_week_20261204.camera_geometry_gate.qualify import read, sha, write
from . import sweep, translation_control as control
from .geometry import Gripper


HERE = Path(__file__).resolve().parent
LOCK = HERE / 'camera_truth_lock.json'


def freeze():
    plan = read(control.LOCK)
    clean = HERE / 'translation_clean.json'
    assert read(clean)['lock'] == sha(control.LOCK) and read(clean)['passed_clean']
    reset = Path(read(control.reference.LOCK)['reset'])
    raw = reset.with_name('resets.jsonl')
    assert read(reset)['raw'] == sha(raw)
    ids = {key for stage in plan['groups'].values() for group in stage for key in group}
    rows = [r for r in map(json.loads, raw.read_text().splitlines()) if r['case'] in ids]
    assert len(rows) == len(ids) == 60
    src = [Path(__file__), HERE / 'CAMERA_TRUTH.sbatch', control.LOCK, clean, reset, raw, sweep.CALIBRATION,
           sweep.GRIPPER_XML, sweep.prior.MANIFEST]
    src.extend(sweep.prior.LIBRARY / f'task_{i}/verified.json' for i in range(10))
    write(LOCK, dict(sources={str(p): sha(p) for p in src}, case_records=str(raw), case_ids=sorted(ids),
                     scope='Independently read true camera/scene coordinates from archived, exposed initial states after controller freeze.',
                     used_for_policy=0, new_scored_rollouts=0, plus_training_inputs=0))


def run(task, output):
    import torch
    from expanded_plus.environment import official_state
    from expanded_plus.protocol import CONFIG, VENDOR
    from evaluation_exposure.smoke_layout_reset import WARMUP, digest_array
    from simulator_logging import prepare_simulator_logging

    lock = read(LOCK)
    assert os.environ['CUDA_VISIBLE_DEVICES'] == ''
    assert all(sha(Path(p)) == h for p, h in lock['sources'].items())
    camera_map = read(sweep.CALIBRATION)['camera_calibration']
    clean = read(sweep.prior.MANIFEST)['tasks']
    by_instruction = {r['instruction']: int(key) for key, r in clean.items()}
    accepted = set(lock['case_ids'])
    all_rows = map(json.loads, Path(lock['case_records']).read_text().splitlines())
    selected = [row for row in all_rows if row['case'] in accepted and row['case_spec']['task_index'] == task]
    assert len(selected) == 6
    folder = output / f'task_{task}'
    folder.mkdir()
    prepare_simulator_logging(folder)
    os.environ['LIBERO_CONFIG_PATH'] = str(CONFIG)
    sys.path.insert(0, str(VENDOR))
    from libero.libero.envs.env_wrapper import ControlEnv

    torch.set_num_threads(1)
    model, records = Gripper(sweep.GRIPPER_XML), []
    for row in selected:
        case, starting = row['case_spec'], row['first']
        reference = case['seed']
        random.seed(reference)
        np.random.seed(reference)
        torch.manual_seed(reference)
        env = ControlEnv(case['virtual_bddl'], has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False)
        try:
            assert env.noise == case['expected_noise_code'] == 0
            env.seed(reference)
            env.reset()
            observation = env.set_init_state(official_state(case))
            for _ in range(10):
                observation, _, _, _ = env.step(WARMUP)
            assert digest_array(env.get_sim_state()) == starting['post_warmup_simulator_state_sha256']
            assert not env.check_success()
            instruction = starting['instruction']
            real_task = by_instruction[instruction]
            roles = read(sweep.prior.LIBRARY / f'task_{real_task}/verified.json')['names']
            positions = np.stack([env.env.object_states_dict[name].get_geom_state()['pos'].copy() for name in roles])
            eef = Rotation.from_quat(observation['robot0_eef_quat']).as_rotvec()
            hand = np.r_[observation['robot0_eef_pos'], eef, observation['robot0_gripper_qpos']]
            flange = model.world_points(hand)[1:2]
            idx = env.sim.model.camera_name2id('agentview')
            sim, terms = env.sim.data, env.sim.model
            true_camera = dict(world_xyz=sim.cam_xpos[idx].copy().tolist(), world_rotation=sim.cam_xmat[idx].reshape(3, 3).copy().tolist(),
                               fovy=float(terms.cam_fovy[idx]))
            nominal_camera = camera_map[instruction]['geometry']['external']
            points = np.vstack([flange, positions])
            measured, depth_m = sweep.project(true_camera, points, sweep.CHANGES['identity'])
            nominal, depth_n = sweep.project(nominal_camera, points, sweep.CHANGES['identity'])
            inside = sweep.in_frame(measured, depth_m) & sweep.in_frame(nominal, depth_n)
            assert inside[1:].any()
            records.append(dict(case=row['case'], task=task, category=case['category'], physics=starting['post_warmup_simulator_state_sha256'],
                                roles=['flange', *roles], visible=inside.tolist(), measured_px=(128.-measured).tolist(),
                                nominal_px=(128.-nominal).tolist(), world_points=points.tolist()))
        finally:
            env.close()
        print('verified camera geometry for exposed diagnostic', row['case'], flush=True)
    write(folder / 'verified.json', dict(lock=sha(LOCK), rows=records, plus_training_inputs=0, scored_rollouts=0))


def report(output):
    lock = read(LOCK)
    receipts = [output / f'task_{task}/verified.json' for task in range(10)]
    rows = []
    for path in receipts:
        r = read(path)
        assert r['lock'] == sha(LOCK) and r['plus_training_inputs'] == r['scored_rollouts'] == 0
        rows.extend(r['rows'])
    assert sorted(row['case'] for row in rows) == lock['case_ids']
    write(output / 'verified.json', dict(lock=sha(LOCK), rows=rows, sources={str(p): sha(p) for p in receipts},
                                        plus_training_inputs=0, scored_rollouts=0))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('freeze', 'run', 'report'))
    parser.add_argument('output', type=Path, nargs='?')
    parser.add_argument('task', type=int, nargs='?')
    a = parser.parse_args()
    {'freeze': freeze, 'run': lambda: run(a.task, a.output), 'report': lambda: report(a.output)}[a.mode]()
