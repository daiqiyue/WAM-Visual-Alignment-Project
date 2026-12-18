"""Compare two frozen aperture alarms with independently replayed simulator contacts."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from ..camera_geometry_gate.qualify import ALIGN, read, sha, write
from ..clean_appearance_router import official_failure_replay as replay
from ..first_grasp_gate import shadow as panel
from ..first_grasp_gate.physical_readback import trial
from ..layout_support_diagnostic.closure_timing import read_bank
from ..later_grasp_gate import hold_loss, hold_loss_shadow
from . import carry_check, task_identity_recheck


HERE = carry_check.HERE
LOCK = HERE / 'alarm_physics_lock.json'
CARRY = HERE / 'task_id_carry_verified.json'
HOLD = HERE / 'task_id_hold_verified.json'
SHARDS = 12


def freeze():
    corrected = task_identity_recheck.checked()
    panel_data = panel.checked()
    carry, hold = read(CARRY), read(HOLD)
    for proof in (carry, hold):
        assert proof['lock'] == sha(task_identity_recheck.LOCK)
        assert proof['plus_training_inputs'] == proof['new_policy_scores'] == 0
        assert all(sha(Path(p)) == h for p, h in proof['sources'].items())
    hold_alarms = {r['case']: r['proposal'] for r in hold['proposals']}
    bank, events, bank_files = read_bank()
    carry_plan = read(carry_check.LOCK)
    floors = defaultdict(dict)
    for row in carry_plan['roles'].values():
        floors[row['task']][row['role']] = row['floor_m']
    files = {
        Path(__file__), HERE/'ALARM_PHYSICS.sbatch', HERE/'alarm_physics.md',
        CARRY, HOLD, task_identity_recheck.LOCK, panel.PLAN, carry_check.LOCK,
        hold_loss_shadow.LOCK, hold_loss.DETECTOR, Path(carry_check.__file__),
        Path(hold_loss.__file__), Path(replay.__file__),
        ALIGN/'v149_background_contact_replay/replay.py', ALIGN/'expanded_plus/environment.py',
    }
    files.update(bank_files)
    cases = {}
    for row in carry['rows']:
        cid = row['case']
        if not row['eligible_times'] and cid not in hold_alarms:
            continue
        task = corrected['mappings'][cid]['clean_bank_task']
        ref = panel_data['records'][cid]
        path = Path(ref['receipt'])
        receipt, inputs = trial(path)
        assert sha(path) == ref['digest'] and receipt['choice'] == 'retrieval'
        assert receipt['first']['instruction'] == corrected['mappings'][cid]['instruction']
        assert task is not None
        commands = np.load(inputs['actions'], allow_pickle=False)[:, 6]
        end = min(len(commands), carry_plan['prior_switches'].get(cid, len(commands))) - 1
        schedules = {e: carry_check.schedule(cmd, events[task][e]['labels']) for e, cmd in bank[task].items()}
        checks = carry_check.eligible_ticks(commands, bank[task], schedules, floors[task], end)
        assert len(checks) == row['eligible_times']
        if cid in hold_alarms:
            assert hold_alarms[cid]['tick'] <= end
        files.update(Path(p) for p in inputs.values())
        cases[cid] = dict(case=ref['case'], task=task, paths=inputs, cutoff=end,
                          carry_checks=checks, carry_alarm=row['new_return'], hold_alarm=hold_alarms.get(cid),
                          parent_success=bool(row['parent_success']))
    assert sum(bool(r['carry_checks']) for r in cases.values()) == carry['eligible'] == 133
    assert sum(r['carry_alarm'] is not None for r in cases.values()) == 59
    assert sum(r['hold_alarm'] is not None for r in cases.values()) == 11
    order = sorted(cases, key=lambda cid: (-read(Path(cases[cid]['paths']['receipt']))['steps'], cid))
    write(LOCK, dict(sources={str(p): sha(p) for p in sorted(files)}, cases=cases,
                      shards=[order[i::SHARDS] for i in range(SHARDS)],
                      plus_training_inputs=0, new_policy_rollouts=0))
    print('Frozen physical readback on all eligible carry cases and every hold alarm', len(cases), flush=True)


def checked():
    plan = read(LOCK)
    assert plan['new_policy_rollouts'] == plan['plus_training_inputs'] == 0
    assert all(sha(Path(p)) == h for p, h in plan['sources'].items())
    return plan


def runs(mask, start, end):
    """Return block start indices with three consecutive true samples."""
    view = mask[start:end]
    return np.flatnonzero(view[:-2] & view[1:-1] & view[2:]) + start


def evidence(row, trace, poses, floors, detector, commands):
    samples = trace.samples
    assert len(poses) == len(samples) == len(commands) + 1
    contacts = np.asarray([q[1] for q in samples]) == 3
    predicates = np.asarray([q[3] for q in samples], dtype=bool)
    closed = np.r_[False, commands > 0]
    indices = {goal[1]: trace.names.index(trace.subject_bodies[goal[1]])
               for goal in trace.goals if len(goal) > 1}
    movable = {role: column for role, column in indices.items() if trace.movable[column]}
    pair_width = carry_check.widths(poses[::8])

    def state(t, role):
        assert closed[t] and role in movable
        column = movable[role]
        goals = [i for i, goal in enumerate(trace.goals) if len(goal) > 1 and goal[1] == role]
        start = int(np.flatnonzero(~closed[:t + 1])[-1]) + 1
        after = np.flatnonzero(~closed[t + 1:])
        release = int(after[0] + t + 1) if len(after) else len(closed)
        window = max(start, t - 7)
        earlier = runs(contacts[:, column], start, t + 1)
        recent = bool(contacts[window:t + 1, column].any())
        other = sorted(other for other, i in movable.items() if i != column and
                       len(runs(contacts[:, i], window, t + 1)))
        later = runs(contacts[:, column], t + 1, release)
        satisfied = bool(predicates[t, goals].all())
        return dict(
            role=role, close_begin=start, release=release, on_goal=satisfied,
            saw_sustained_contact=bool(len(earlier)), recent_bilateral_contact=recent,
            other_roles_contact=other, still_empty_elsewhere=not recent and not other,
            still_empty_before_goal=not (recent or other or satisfied),
            later_grasp_same_closure=int(later[0]) if len(later) else None,
            goal_at_end=bool(predicates[-1, goals].all()),
        )

    observed = []
    for tick, role, donors in row['carry_checks']:
        width = float(max(pair_width[tick // 8 - 1:tick // 8 + 1]))
        floor = floors[row['task'], role]
        alarm = width < floor
        observed.append(dict(tick=tick, aperture_m=width, floor_m=floor, donors=donors, alarm=alarm,
                             contact=state(tick, role)))
    first = next((o for o in observed if o['alarm']), None)
    expected = row['carry_alarm']
    assert (first is None) == (expected is None)
    if first:
        assert all(first[k] == expected[k] for k in ('tick', 'aperture_m', 'floor_m', 'donors'))
        assert first['contact']['role'] == expected['role']

    loss = row['hold_alarm']
    if loss:
        tick = loss['tick']
        checks = hold_loss.alarms(commands[:tick], poses[:tick + 1:8], detector)
        ready = next(s for s in checks if s['tick'] == tick)
        assert all(loss[k] == v for k, v in ready.items())
        status = [state(tick, role) for role in sorted(movable)]
        lost = sorted(s['role'] for s in status if s['saw_sustained_contact'] and s['still_empty_before_goal'])
        loss = dict(alarm=loss, contacts=status, lost_unsatisfied_roles=lost)
    return dict(carry_windows=observed, first_carry_alarm=first, hold_alarm=loss)


def run(slot, out):
    import torch
    from expanded_plus.protocol import CONFIG, VENDOR
    from simulator_logging import prepare_simulator_logging

    assert os.environ['CUDA_VISIBLE_DEVICES'] == '' and os.environ['MUJOCO_GL'] == 'disable'
    plan = checked()
    out.mkdir()
    prepare_simulator_logging(out)
    os.environ['LIBERO_CONFIG_PATH'] = str(CONFIG)
    sys.path.insert(0, str(VENDOR))
    from libero.libero.envs.env_wrapper import ControlEnv
    from robosuite.utils.transform_utils import quat2axisangle

    torch.set_num_threads(1)
    floors = {(r['task'], r['role']): r['floor_m'] for r in read(carry_check.LOCK)['roles'].values()}
    detector = read(hold_loss.DETECTOR)
    next_progress = replay.progress
    rows = []
    for cid in plan['shards'][slot]:
        row = plan['cases'][cid]
        commands = np.load(row['paths']['actions'], allow_pickle=False)[:, 6]
        history = []

        class Readout(ControlEnv):
            def step(self, action):
                result = super().step(action)
                obs = result[0]
                q = obs['robot0_gripper_qpos']
                pose = np.concatenate([obs['robot0_eef_pos'], quat2axisangle(obs['robot0_eef_quat']), q])
                history.append(pose.astype(np.float32))
                return result

        def progress(trace):
            sampled = np.asarray(history[-len(trace.samples):])
            return dict(next_progress(trace), alarms=evidence(row, trace, sampled, floors, detector, commands))

        with patch.object(replay, 'progress', progress):
            result = replay.replay(row['case'], row['paths'], Readout)
        receipt = read(Path(row['paths']['receipt']))
        assert result['outcome'] == int(receipt['success'])
        rows.append(dict(case=cid, task=row['task'], category=row['case']['category'],
                         reference_outcome=result['outcome'], guarded_outcome=row['parent_success'],
                         receipt=sha(Path(row['paths']['receipt'])), **result['alarms']))
        print('Exact alarm physical replay', cid, bool(row['carry_alarm']), bool(row['hold_alarm']), flush=True)
    write(out/'verified.json', dict(lock=sha(LOCK), slot=slot, rows=rows, plus_training_inputs=0, new_policy_rollouts=0))


def carry_count(windows):
    return dict(windows=len(windows),
                already_on_goal=sum(w['on_goal'] for w in windows),
                recent_two_finger_contact=sum(w['recent_bilateral_contact'] for w in windows),
                contact_with_another_goal_role=sum(bool(w['other_roles_contact']) for w in windows),
                no_contact_and_goal_pending=sum(w['still_empty_before_goal'] for w in windows),
                regained_same_closure_without_intervention=sum(w['later_grasp_same_closure'] is not None for w in windows))


def report():
    plan = checked()
    rows, sources = [], {}
    for slot in range(SHARDS):
        matching = list(HERE.glob(f'alarm_physics_{slot}_CPU_*/verified.json'))
        path, = matching
        p = read(path)
        assert p['lock'] == sha(LOCK) and p['slot'] == slot and p['new_policy_rollouts'] == p['plus_training_inputs'] == 0
        assert [r['case'] for r in p['rows']] == plan['shards'][slot]
        sources[str(path)] = sha(path)
        rows.extend(p['rows'])
    assert len(rows) == len(plan['cases']) and len({r['case'] for r in rows}) == len(rows)
    carry = [r for r in rows if r['first_carry_alarm']]
    hold = [r for r in rows if r['hold_alarm']]
    assert len(carry) == 59 and len(hold) == 11
    windows = defaultdict(list)
    for r in rows:
        for w in r['carry_windows']:
            windows['alarm' if w['alarm'] else 'no_alarm'].append(w['contact'])
    hold_counts = Counter((bool(r['hold_alarm']['lost_unsatisfied_roles']), r['guarded_outcome']) for r in hold)
    metrics = dict(carry_windows={k: carry_count(v) for k, v in windows.items()},
                   first_carry_alarm=carry_count([r['first_carry_alarm']['contact'] for r in carry]),
                   carry_cases_with_physically_supported_alarm=sum(
                       r['first_carry_alarm']['contact']['still_empty_before_goal'] for r in carry),
                   hold_physically_supported=sum(bool(r['hold_alarm']['lost_unsatisfied_roles']) for r in hold),
                   hold_truth_and_original_success=[dict(supported=s, previous_success=y, cases=n)
                                                    for (s, y), n in sorted(hold_counts.items())])
    write(HERE/'alarm_physics_verified.json', dict(lock=sha(LOCK), sources=sources, rows=rows, metrics=metrics,
                                                  plus_training_inputs=0, new_policy_rollouts=0))
    print('Aperture alarms against contact and goal state', metrics, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('step', choices=('freeze', 'run', 'report'))
    parser.add_argument('--slot', type=int)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    if args.step == 'run':
        run(args.slot, args.out)
    else:
        {'freeze': freeze, 'report': report}[args.step]()
