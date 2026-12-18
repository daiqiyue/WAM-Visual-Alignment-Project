"""Locate where the three matched first-grasp retry policies diverge in physics."""

from argparse import ArgumentParser
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from ..camera_geometry_gate.qualify import ALIGN, read, sha, write
from ..clean_appearance_router import official_failure_replay as replay
from ..first_grasp_gate import shadow
from ..first_grasp_gate.physical_readback import trial
from . import alarm_physics, return_retry


HERE = return_retry.HERE
LOCK = HERE/'retry_physics_lock.json'
SUMMARY = HERE/'return_retry_verified.json'
BASE = 'immediate_native_return'
ARMS = (BASE, *return_retry.ARMS)
SHARDS = 8


def freeze():
    full, plan = read(SUMMARY), return_retry.checked()
    dev = shadow.checked()
    assert full['lock'] == sha(return_retry.LOCK) and full['plus_training_inputs'] == 0
    assert len(full['rows']) == 320 and full['evaluated_arms'] == 48
    files = {SUMMARY, return_retry.LOCK, shadow.PLAN, Path(__file__), HERE/'RETRY_PHYSICS.sbatch',
             Path(replay.__file__), Path(alarm_physics.__file__), ALIGN/'v149_background_contact_replay/replay.py'}
    cases = {}
    for row in full['rows']:
        cid = row['case']
        if not row['trajectories'] or row['category']=='Clean':
            continue
        anchor = plan['cases'][cid]
        references = {BASE: Path(anchor['guarded'])}
        roles = set()
        for arm in return_retry.ARMS:
            accepted = return_retry.accepted(cid, arm)
            assert accepted == row['trajectories'][arm] and accepted['retry_packets'] == 9
            roles.add(accepted['decision']['role'])
            marker = Path(accepted['proof'])
            references[arm] = marker.with_name('verified.json')
            files.add(marker)
        role, = roles
        trajectories = {}
        for arm, path in references.items():
            receipt, assets = trial(path)
            assert receipt['case'] == cid and bool(receipt['success']) == bool(row['scores'][arm])
            assert receipt['steps'] > anchor['switch']
            files.update(Path(p) for p in assets.values())
            trajectories[arm] = assets
        cases[cid] = dict(case=dev['records'][cid]['case'], role=role, switch=anchor['switch'],
                         paths=trajectories, scores=row['scores'])
    assert len(cases) == 23
    order = sorted(cases, key=lambda c:(-sum(read(Path(a['receipt']))['steps'] for a in cases[c]['paths'].values()), c))
    write(LOCK, dict(sources={str(p): sha(p) for p in sorted(files)}, cases=cases,
                      shards=[order[i::SHARDS] for i in range(SHARDS)], plus_training_inputs=0, new_policy_rollouts=0))
    print('Frozen exact motion readback', len(cases), 'starts and', 3*len(cases), 'action tapes', flush=True)


def stage(trace, role, start):
    column = trace.names.index(trace.subject_bodies[role])
    goals = [i for i, goal in enumerate(trace.goals) if len(goal) > 1 and goal[1] == role]
    samples = trace.samples
    qualified = np.asarray([bool(q[0]) and q[1][column] == 3 for q in samples])
    motion = np.linalg.norm(np.asarray([q[2][column] for q in samples]) - samples[start][2][column], axis=1)
    goal = np.asarray([all(q[3][g] for g in goals) for q in samples])
    end = min(start + 72, len(samples) - 1)
    touch = alarm_physics.runs(qualified, start + 1, len(samples))
    moved = np.flatnonzero(motion[start + 1:] > .02) + start + 1
    placed = np.flatnonzero(goal[start + 1:]) + start + 1

    def first(x):
        return int(x[0]) if len(x) else None

    return dict(contact_before_switch=bool(len(alarm_physics.runs(qualified, 0, start + 1))),
                reached_role_goal_at_switch=bool(goal[start]), contact_in_72=bool(np.any(touch + 2 <= end)),
                motion_in_72=bool(np.any(moved <= end)), goal_in_72=bool(np.any(placed <= end)),
                next_stable_contact=first(touch), next_two_cm_motion=first(moved), next_role_goal=first(placed),
                role_goal_at_end=bool(goal[-1]), role_grasped_after_switch=bool(len(touch)), steps=len(samples) - 1)


def checked():
    plan = read(LOCK)
    assert plan['new_policy_rollouts'] == plan['plus_training_inputs'] == 0
    assert all(sha(Path(p)) == digest for p, digest in plan['sources'].items())
    return plan


def run(slot, out):
    import torch
    from expanded_plus.protocol import CONFIG, VENDOR
    from simulator_logging import prepare_simulator_logging

    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['MUJOCO_GL']=='disable'
    plan = checked()
    out.mkdir()
    prepare_simulator_logging(out)
    os.environ['LIBERO_CONFIG_PATH'] = str(CONFIG)
    sys.path.insert(0, str(VENDOR))
    from libero.libero.envs.env_wrapper import ControlEnv

    torch.set_num_threads(1)
    original = replay.progress
    rows = []
    for cid in plan['shards'][slot]:
        item = plan['cases'][cid]
        arms = {}

        def inspect(trace):
            return dict(original(trace), retry=stage(trace, item['role'], item['switch']))

        with patch.object(replay, 'progress', inspect):
            for arm in ARMS:
                readback = replay.replay(item['case'], item['paths'][arm], ControlEnv)
                assert readback['outcome'] == item['scores'][arm]
                arms[arm] = dict(readback['retry'], success=bool(readback['outcome']))
        rows.append(dict(case=cid, category=item['case']['category'], switch=item['switch'], role=item['role'], arms=arms))
        print('Verified retry stage', cid, {a: arms[a]['next_stable_contact'] for a in ARMS}, flush=True)
    write(out/'verified.json', dict(lock=sha(LOCK), slot=slot, rows=rows, plus_training_inputs=0, new_policy_rollouts=0))


def report():
    plan = checked()
    files, rows = {}, []
    for i, expected in enumerate(plan['shards']):
        path, = HERE.glob(f'retry_physics_{i}_CPU_*/verified.json')
        result = read(path)
        assert result['lock'] == sha(LOCK) and result['slot'] == i
        assert result['plus_training_inputs'] == result['new_policy_rollouts'] == 0
        assert [r['case'] for r in result['rows']] == expected
        files[str(path)] = sha(path)
        rows.extend(result['rows'])
    assert len(rows) == 23 and {r['case'] for r in rows} == plan['cases'].keys()
    for r in rows:
        assert len({a['reached_role_goal_at_switch'] for a in r['arms'].values()}) == 1
        assert len({a['contact_before_switch'] for a in r['arms'].values()}) == 1
    endpoints = ('contact_in_72', 'motion_in_72', 'goal_in_72', 'role_grasped_after_switch',
                 'role_goal_at_end', 'success')
    metrics = {}
    groups = {'all_switched': rows,
              'previously_failed': [r for r in rows if not r['arms'][BASE]['success']],
              'previously_successful': [r for r in rows if r['arms'][BASE]['success']],
              'role_pending_at_switch': [r for r in rows if not r['arms'][BASE]['reached_role_goal_at_switch']]}
    for name, sample in groups.items():
        metrics[name] = dict(cases=len(sample), arms={
            arm: {endpoint: sum(r['arms'][arm][endpoint] for r in sample) for endpoint in endpoints}
            for arm in ARMS})
    write(HERE/'retry_physics_verified.json', dict(lock=sha(LOCK), sources=files, rows=rows, metrics=metrics,
                                                   plus_training_inputs=0, new_policy_rollouts=0))
    print('Verified physical retry endpoints', metrics, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('freeze', 'run', 'report'))
    parser.add_argument('--slot', type=int)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    if args.mode == 'run':
        run(args.slot, args.out)
    else:
        {'freeze': freeze, 'report': report}[args.mode]()
