"""Check existing guard decisions on archived camera trajectories without applying them."""

from collections import Counter, defaultdict
import os
from pathlib import Path
import sys

import numpy as np

from ..camera_geometry_gate.qualify import read, sha, write
from ..first_grasp_gate import shadow as early
from ..first_grasp_gate.monitor import check_window, decision, prediction
from ..later_grasp_gate import direct as later


HERE = Path(__file__).resolve().parent
CAMERA = HERE.parent/'camera_geometry_gate'
LOCK = CAMERA/'landmark_camera_confirmation_execution.json'
REPORT = CAMERA/'landmark_camera_confirmation_verified.json'


def checks(case, path, env, receipt, task, fitted, detector, eligible, late_floors, schedules, bank):
    if receipt['choice'] != 'retrieval':
        return dict(check='native')
    tape = path.with_name('actions.npy')
    assert sha(tape) == receipt['assets']['actions.npy']
    actions = np.load(tape, allow_pickle=False)
    assert actions.shape == (receipt['steps'], 7)
    diagnostics = {}
    if task in eligible:
        limit = fitted['horizons'][str(task)]
        horizon = check_window(actions[:, 6], limit)
        if horizon is not None and horizon[-1] < len(actions):
            poses = early.prefix_pose(case, env, actions, path, horizon[-1])
            monitor = decision(actions[:, 6], poses, limit, detector, fitted['floors'][str(task)])
            assert monitor['tick'] == horizon[-1]
            diagnostics['early'] = monitor
            if monitor['would_return']:
                return dict(check='early', tick=monitor['tick'], **diagnostics)
    if task in late_floors:
        horizon = fitted['horizons'].get(str(task), 0)
        times = sorted({item['tick'] for item in schedules[task].values()
                        if horizon < item['tick'] < len(actions)})
        for tick in times:
            proposal = later.agreed_stage(actions[:tick, 6], bank[task], schedules[task])
            if proposal is None:
                continue
            poses = early.prefix_pose(case, env, actions, path, tick)
            monitor = prediction(poses, proposal['close'], tick, detector)
            diagnostics.update(stage=proposal, late=monitor)
            if monitor['aperture_m'] < late_floors[task] and not monitor['declared']:
                return dict(check='later', tick=tick, **diagnostics)
            break
    return dict(check='none', **diagnostics)


def run():
    import torch
    from expanded_plus.protocol import CONFIG, VENDOR
    from simulator_logging import prepare_simulator_logging

    assert os.environ['CUDA_VISIBLE_DEVICES'] == '' and os.environ['MUJOCO_GL'] == 'disable'
    plan, report = read(LOCK), read(REPORT)
    assert report['lock'] == sha(LOCK) and report['actual_trajectories'] == 180
    assert plan['plus_training_inputs'] == report['plus_training_inputs'] == 0
    assert len(report['rows']) == 60 and plan['cases'].keys() == {row['case'] for row in report['rows']}
    fitted, detector, guard_fit, late_lock = (read(path) for path in
        (early.FIT, early.DETECTOR, later.CALIBRATION, later.shadow.LOCK))
    proof = read(early.QUALIFIED)
    assert proof['fit'] == sha(early.FIT) and proof['plus_training_inputs'] == 0
    mapping_path = Path(read(early.PLAN)['mapping'])
    instruction_tasks = read(mapping_path)['instruction_map']
    eligible = set(proof['eligible'])
    late_floors = {t: guard_fit['floors'][str(t)] for t in late_lock['qualified_clean_tasks']}
    schedules = defaultdict(dict)
    for row in guard_fit['attempts']:
        schedules[row['task']][row['episode']] = row
    bank, _, _ = later.read_bank()
    prepare_simulator_logging(HERE)
    sys.path.insert(0, str(VENDOR))
    os.environ['LIBERO_CONFIG_PATH'] = str(CONFIG)
    torch.set_num_threads(1)
    from libero.libero.envs.env_wrapper import ControlEnv

    rows, counts = [], Counter()
    for row in report['rows']:
        cid, official_task = row['case'], int(row['task'])
        case = plan['cases'][cid]
        assert case['task_index'] == official_task
        policy_task = instruction_tasks[plan['witnesses'][cid]['instruction']]
        out = {}
        for arm in ('router', 'repair_router'):
            path = Path(row['receipts'][arm])
            receipt = read(path)
            assert receipt['case'] == cid and receipt['execution'] == report['lock']
            assert receipt['first'] == plan['witnesses'][cid]
            assert receipt['choice'] == row['actor'] and int(receipt['success']) == row[arm]
            proposed = checks(case, path, ControlEnv, receipt, policy_task, fitted, detector, eligible,
                              late_floors, schedules, bank)
            out[arm] = dict(proposed, existing_success=receipt['success'], receipt=sha(path))
            counts[case['category'], arm, proposed['check']] += 1
        rows.append(dict(case=cid, official_task=official_task, policy_task=policy_task,
                         category=case['category'], repaired=row['updated'], arms=out))
        print('Guard shadow', cid, out['router']['check'], out['repair_router']['check'], flush=True)
    files = (Path(__file__), LOCK, REPORT, early.FIT, early.DETECTOR, early.QUALIFIED, early.PLAN, mapping_path,
             later.CALIBRATION, later.shadow.LOCK, Path(early.__file__), Path(later.__file__))
    write(HERE/'camera_shadow_verified_v2.json', dict(sources={str(path): sha(path) for path in files},
          counts={'|'.join(key): value for key, value in counts.items()}, rows=rows,
          supersedes=sha(HERE/'camera_shadow_verified.json'),
          new_policy_rollouts=0, plus_training_inputs=0))


if __name__ == '__main__':
    run()
