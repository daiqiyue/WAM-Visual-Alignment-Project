"""Locate task progress in already-scored, discordant official trajectories."""

from argparse import ArgumentParser
import json
import os
from pathlib import Path
import random
import sys

import numpy as np

from .paired_routing_analysis import file_digest, read_complete


HERE = Path(__file__).resolve().parent
LOCK = HERE / 'official_failure_replay_lock_v2.json'
OFFICIAL = HERE.parents[1] / 'expanded_plus/protocol.json'
ARMS = ('native', 'router')


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    with path.open('x') as handle:
        json.dump(value, handle, indent=2)
        handle.write('\n')


def freeze():
    rows, sources = read_complete(HERE / 'expanded_results')
    rows = [row for row in rows if row['category'] != 'Clean' and row['native'] != row['success']]
    assert len(rows) == 50 and sum(row['success'] for row in rows) == 36
    cases = {row['case_id']: row for row in read(OFFICIAL)['cases']}
    alignment = OFFICIAL.parents[1]
    files = [OFFICIAL, Path(__file__), HERE / 'OFFICIAL_FAILURE_REPLAY.sbatch',
             HERE / 'official_failure_replay_lock.json', HERE / 'official_failure_replay_v1.py',
             OFFICIAL.with_name('environment.py'), alignment / 'evaluation_exposure/smoke_layout_reset.py',
             alignment / 'v149_background_contact_replay/replay.py',
             alignment / 'vendor/LIBERO-plus/libero/libero/envs/env_wrapper.py']
    plan = []
    for row in rows:
        case = cases[row['case']]
        assert case['task_index'] == row['task'] and case['category'] == row['category']
        actors = {}
        for arm in ARMS:
            receipt = Path(row[arm + '_receipt'])
            record = read(receipt)
            assert record['case'] == row['case'] and record['arm'] == arm
            assert record['success'] == row['success' if arm == 'router' else arm]
            paths = {name: receipt.with_name(name) for name in ('actions.npy', 'initial_sim_state.npy')}
            assert all(file_digest(path) == record['assets'][name] for name, path in paths.items())
            actors[arm] = dict(receipt=str(receipt), actions=str(paths['actions.npy']), initial=str(paths['initial_sim_state.npy']))
            files.extend([receipt, *paths.values()])
        plan.append(dict(case=case, actors=actors))
    smoke = [next(record['case']['case_id'] for record in plan if record['case']['category'] == category)
             for category in ('Background Textures', 'Objects Layout', 'Robot Initial States', 'Sensor Noise')]
    write(LOCK, dict(scored_table=sources, sources={str(path): file_digest(path) for path in files},
                     rows=plan, smoke=smoke, scope='All 50 native/router OOD discordances already scored; no policy calls.'))


def progress(trace):
    samples = trace.samples
    goals = np.asarray([row[-1] for row in samples], dtype=bool)
    close = np.asarray([bool(row[0]) for row in samples])
    hands = np.asarray([row[1] for row in samples])
    xyz = np.asarray([row[2] for row in samples])

    def first(mask):
        matches = np.flatnonzero(mask)
        return int(matches[0]) if len(matches) else None

    subjects = {}
    for column, name in enumerate(trace.names):
        contact = (hands[:, column] == 3) & close
        sustained = first(contact[:-2] & contact[1:-1] & contact[2:])
        subjects[name] = dict(movable=bool(trace.movable[column]), sustained_bilateral_closed_step=sustained,
                              moves_two_cm_step=first(np.linalg.norm(xyz[:, column] - xyz[0, column], axis=1) > .02))
    return dict(predicates=[dict(goal=goal, initially=bool(col[0]), first_true_step=first(col), at_end=bool(col[-1]))
                            for goal, col in zip(trace.goals, goals.T)], subjects=subjects,
                simultaneous_goal_step=first(goals.all(axis=1)))


def replay(case, paths, environment):
    import torch
    from expanded_plus.environment import official_state
    from evaluation_exposure.smoke_layout_reset import WARMUP, digest_array
    from v149_background_contact_replay.replay import Trace

    source = read(paths['receipt'])
    seed = case['seed']
    initial = official_state(case)
    actions = np.load(paths['actions'], allow_pickle=False)
    assert actions.shape == (source['steps'], 7) and np.isfinite(actions).all()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    env = environment(bddl_file_name=case['virtual_bddl'], has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False)
    try:
        image_noise = env.noise
        assert image_noise == case['expected_noise_code']
        # The wrapper applies this code to agentview_image after advancing physics.
        # Archived-action replay renders no pixels and never computes a new command.
        env.noise = 0
        env.seed(seed)
        env.reset()
        env.set_init_state(initial)
        for _ in range(10):
            env.step(WARMUP)
        start = env.get_sim_state()
        np.testing.assert_array_equal(start, np.load(paths['initial'], allow_pickle=False))
        assert digest_array(start) == source['first']['post_warmup_simulator_state_sha256']
        trace = Trace(env)
        trace.record(env, None)
        for step, action in enumerate(actions, 1):
            _, _, done, _ = env.step(action.tolist())
            trace.record(env, bool(action[6] > 0))
            if done or env.check_success():
                assert step == len(actions), (case['case_id'], step, len(actions))
        assert bool(env.check_success()) == bool(source['success']), case['case_id']
        return dict(outcome=int(source['success']), steps=len(actions), skipped_image_noise_code=image_noise, **progress(trace))
    finally:
        env.close()


def run(mode, output):
    import torch
    from expanded_plus.protocol import CONFIG, VENDOR
    from simulator_logging import prepare_simulator_logging

    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    plan = read(LOCK)
    assert all(file_digest(Path(path)) == digest for path, digest in plan['sources'].items())
    output.mkdir()
    prepare_simulator_logging(output)
    os.environ['LIBERO_CONFIG_PATH'] = str(CONFIG)
    sys.path.insert(0, str(VENDOR))
    from libero.libero.envs import env_wrapper

    assert Path(env_wrapper.__file__).resolve().is_relative_to(VENDOR)
    torch.set_num_threads(1)
    rows = []
    smoke = set(plan['smoke'])
    for record in plan['rows']:
        case = record['case']
        cid = case['case_id']
        if (cid in smoke) != (mode == 'smoke'):
            continue
        actors = {arm: replay(case, paths, env_wrapper.ControlEnv) for arm, paths in record['actors'].items()}
        row = dict(case=cid, task=case['task_index'], category=case['category'], actors=actors)
        rows.append(row)
        write(output / f'{cid}.json', row)
        print('verified archived physics', cid, flush=True)
    assert len(rows) == (4 if mode == 'smoke' else 46)
    write(output / 'verified.json', dict(mode=mode, lock=file_digest(LOCK), rows=rows, new_policy_rollouts=0, new_training_examples=0))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('freeze', 'smoke', 'remaining'))
    parser.add_argument('output', type=Path, nargs='?')
    args = parser.parse_args()
    if args.mode == 'freeze':
        freeze()
    else:
        run(args.mode, args.output)
