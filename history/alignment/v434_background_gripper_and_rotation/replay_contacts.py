"""Locate physical progress in archived full-visual and translation-only repairs."""

from argparse import ArgumentParser
from collections import Counter
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

from simulator_logging import prepare_simulator_logging
from v33.common import sha
from v149_background_contact_replay.replay import Trace
from v415_visual_recovery_bound import probe as replay


ROOT = Path(__file__).resolve().parent
COMPONENTS = ROOT.parent / 'v419_background_command_components/verified.json'
VISUAL = replay.BASE / 'verified.json'
PLANNED = replay.PLAN
REFERENCE = ROOT.parent / 'v208_query_free_background_mechanics/all_goal_subjects_20261122.json'
SWITCH = 64
PHYSICS_ATOL = 1e-9


def load_actions(path, expected_hash):
    assert sha(path) == expected_hash
    array = np.load(path, allow_pickle=False)
    assert array.ndim == 2 and array.shape[1] == 7 and np.isfinite(array).all()
    assert np.isin(array[:, 6], [-1, 1]).all()
    return array


def first_true(flags):
    return next((i for i, value in enumerate(flags) if value), None)


def measurements(trace):
    closed = np.asarray([row[0] is True for row in trace.samples])
    bits = np.asarray([row[1] for row in trace.samples])
    positions = np.asarray([row[2] for row in trace.samples])
    predicates = np.asarray([row[3] for row in trace.samples])
    subjects = {}
    for i, name in enumerate(trace.names):
        if not trace.movable[i]:
            continue
        moved = np.linalg.norm(positions[:, i] - positions[0, i], axis=1) >= 0.02
        gripped = closed & (bits[:, i] == 3)
        sustained = gripped[:-2] & gripped[1:-1] & gripped[2:]
        subjects[name] = dict(moved_2cm=first_true(moved), bilateral_closed_three_controls=first_true(sustained))
    initially_false = ~predicates[0]
    return dict(
        subjects=subjects,
        new_predicates_ever=int(np.count_nonzero(predicates[:, initially_false].any(axis=0))),
        new_predicates_retained=int(np.count_nonzero(predicates[-1, initially_false])),
    )


def physical_path(control_env, record, raw_init, commands, reference, expected_success, expected_done):
    env = control_env(record['plus_bddl'], use_camera_obs=False, has_offscreen_renderer=False, has_renderer=False,
                      camera_heights=256, camera_widths=256)
    try:
        replay.initialize(env, raw_init)
        initial = np.load(record['initial'], allow_pickle=False)
        state = replay.physics(env)
        np.testing.assert_allclose(state, initial, atol=PHYSICS_ATOL, rtol=0)
        assert not env.noise and not env.check_success()
        trace = Trace(env)
        trace.record(env, None)
        done = goal = False
        for step, command in enumerate(commands, start=1):
            _, _, done, _ = env.step(command.tolist())
            trace.record(env, bool(command[6] > 0))
            goal = bool(env.check_success())
            if done or goal:
                break
        assert len(trace.samples) == step + 1 and all(trace.samples[-1][-1]) == goal
        assert trace.names == reference['subjects'] and trace.goals == reference['goals']
        signal_error = 0.0
        categorical_match = True
        for actual, archived in zip(trace.samples[:SWITCH + 1], reference['samples'][:SWITCH + 1], strict=True):
            categorical_match &= (actual[0], actual[1], actual[3]) == (archived[0], archived[1], archived[3])
            delta = np.max(np.abs(np.asarray(actual[2]) - np.asarray(archived[2])))
            signal_error = max(signal_error, float(delta))
        concordant = categorical_match and signal_error <= PHYSICS_ATOL and (
            step, bool(done), goal) == (len(commands), expected_done, expected_success)
        return dict(success=goal, done=bool(done), steps=step,
                    archived_steps=len(commands), archived_done=expected_done, archived_success=expected_success,
                    prefix_contacts_and_predicates_match=categorical_match, eligible_for_paired_analysis=concordant,
                    initial_state_max_abs_error=float(np.max(np.abs(state - initial))),
                    max_prefix_subject_xyz_error_m=signal_error, events=measurements(trace) if concordant else None)
    finally:
        env.close()


def run(pilot):
    os.environ['LIBERO_CONFIG_PATH'] = str(replay.ROOT / 'alignment/configs/libero_plus')
    sys.path.insert(0, str(replay.VENDOR))
    prepare_simulator_logging(ROOT / ('headless_pilot' if pilot else 'headless'))
    from libero.libero.envs import env_wrapper

    assert Path(env_wrapper.__file__).is_relative_to(replay.VENDOR)
    torch.set_num_threads(1)
    plan, visual, partial = (replay.read(path) for path in (PLANNED, VISUAL, COMPONENTS))
    references = {row['case']: row['background']['v184'] for row in replay.read(REFERENCE)['rows']}
    full = {row['case']: row for row in visual['rows'] if row['condition'] == 'both_64'}
    assert len(full) == len(partial['rows']) == len(plan['cases']) == 24
    cases = list(plan['cases'])[:1] if pilot else list(plan['cases'])
    rows = {}
    for case in cases:
        record = plan['cases'][case]
        spec = record['case']['spec']
        raw = torch.load(record['plus_init'], weights_only=False, map_location='cpu')[spec['init_state_id']]
        assert replay.array_hash(np.asarray(raw, dtype=np.float64)) == record['raw']
        original = load_actions(record['actions'], record['actions_sha256'])
        pair = partial['rows'][case]['clean_translation']
        full_visual = full[case]
        common = full_visual['branch_physics_sha256']
        assert pair['branch_physics'] == common
        assert replay.array_hash(original[:SWITCH]) == full_visual['past_actions_sha256'] == pair['prefix_hash']
        archived = references[case]
        assert not archived['success'] and archived['steps'] == len(original)
        assert sha(archived['trace']) == archived['trace_sha256']
        reference = replay.read(archived['trace'])
        result = {}
        for label, item, done_key in (('translation_only', pair, 'sim_done'), ('full_visual', full_visual, 'simulator_done')):
            continuation = load_actions(item['actions'], item['actions_sha256'])
            commands = np.concatenate((original[:SWITCH], continuation))
            assert len(commands) == item['final_step']
            result[label] = physical_path(env_wrapper.ControlEnv, record, raw, commands, reference, item['success'], item[done_key])
        rows[case] = result
        print('ARCHIVED_CONTACTS', case,
              *(result[label]['eligible_for_paired_analysis'] for label in ('translation_only', 'full_visual')), flush=True)

    summary = {label: Counter() for label in ('translation_only', 'full_visual')}
    for pair in rows.values():
        if pair['translation_only']['archived_success'] or not pair['full_visual']['archived_success']:
            continue
        for label, data in pair.items():
            bucket = summary[label]
            bucket['full_visual_only_cases'] += 1
            bucket['eligible_paired_cases'] += all(row['eligible_for_paired_analysis'] for row in pair.values())
            if all(row['eligible_for_paired_analysis'] for row in pair.values()):
                events = data['events']
                bucket['any_movable_subject_2cm'] += any(v['moved_2cm'] is not None for v in events['subjects'].values())
                bucket['any_sustained_closed_bilateral'] += any(v['bilateral_closed_three_controls'] is not None
                                                              for v in events['subjects'].values())
                bucket['new_task_predicate_ever'] += events['new_predicates_ever'] > 0
    output = ROOT / ('archived_contacts_pilot.json' if pilot else 'archived_contacts.json')
    if not pilot:
        assert all(count['full_visual_only_cases'] == 14 for count in summary.values())
    with output.open('x') as stream:
        json.dump(dict(start_and_prefix_physics_atol=PHYSICS_ATOL, new_scored_rollouts=0, trajectories_checked=2 * len(cases),
                       sources={str(path): sha(path) for path in (PLANNED, VISUAL, COMPONENTS, REFERENCE)},
                       full_visual_only_cases=summary, rows=rows), stream, indent=2)
        stream.write('\n')
    print('ARCHIVED_CONTACTS_VERIFIED', dict(summary), flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--pilot', action='store_true')
    run(cli.parse_args().pilot)
