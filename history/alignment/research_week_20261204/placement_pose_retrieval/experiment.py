"""Compare clean pose retrieval with the matched source-pose and timing controls."""

from argparse import ArgumentParser
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import random
import sys

import numpy as np

from research_week_20261204.camera_geometry_gate.qualify import read, sha, write
from research_week_20261204.pre_release_geometry.control import load_events
from .policy import ARMS, WAIT, PlacementPoseClock, fixture


HERE = Path(__file__).resolve().parent
WEEK = HERE.parent
LOCK = HERE / 'lock.json'
LABELS = WEEK / 'placement_settle/late_labels_7574534'
OLD = WEEK / 'placement_settle/packet_CPU_7574519'
MEDIANS = WEEK / 'placement_settle/bank_7574216/medians.json'
LAYOUT = WEEK / 'scene_visual/GPU_7557977/validation_predictions.json'
MANIFEST = WEEK / 'camera_geometry_gate/clean_qualification_lock.json'
LIBRARY = WEEK / 'scene_visual/bank_7557976'


def signature(value):
    return hashlib.sha256(np.asarray(value).tobytes()).hexdigest()


def exemplars(task, split):
    path = LABELS / f'task_{task}/labels.json'
    info = read(path)
    assert set(info['trained_ids']) == set(split['train_ids'])
    assert not set(info['trained_ids']) & set(split['val_ids'])
    bank, windows = defaultdict(list), defaultdict(dict)
    supported = read(MEDIANS)[str(task)]
    for row in info['rows']:
        if row['lead'] != 0:
            continue
        goal = tuple(row['goal'])
        assert row['task'] == task and row['episode'] in info['trained_ids'] and row['frame'] == row['phase']
        assert goal[2] in split['names']
        if not supported['/'.join(goal)]['supported']:
            continue
        frame = row['phase']
        item = dict(episode=row['episode'], frame=frame, goal=list(goal), orientation=row['hand'][3:6],
                    grasp_offset=row['local'], object_relative=(np.asarray(row['xyz']) - row['receiver']).tolist())
        bank[goal].append(item)
        assert frame not in windows[row['episode']]
        windows[row['episode']][frame] = item
    assert all(len({row['episode'] for row in items}) >= 5 for items in bank.values())
    registered = load_events(task)
    for episode, items in windows.items():
        expected = {entry['release'] - 1: entry['goal'] for entry in registered[str(episode)]}
        assert all(expected[frame] == item['goal'] for frame, item in items.items())
    return windows, bank


def freeze():
    fixture()
    info = read(MANIFEST)
    assert info['original_clean_only'] and not info['plus_rows']
    proof = read(LABELS / 'verified.json')
    assert sha(MEDIANS) == read(MEDIANS.with_name('verified.json'))['medians']
    assert sha(LAYOUT) == read(LAYOUT.with_name('verified.json'))['assets'][str(LAYOUT)]
    sources = [Path(__file__), HERE / 'policy.py', HERE / 'protocol.md', HERE / 'COMPARE.sbatch',
               MANIFEST, LABELS / 'verified.json', OLD / 'verified.json', MEDIANS, LAYOUT,
               WEEK / 'placement_settle/packet_clean.py', WEEK / 'scene_visual/commands.py',
               WEEK / 'pre_release_geometry/control.py']
    support = {}
    for task in range(10):
        library = LIBRARY / f'task_{task}'
        library_proof = library / 'verified.json'
        lib = library / 'library.npz'
        split = read(library_proof)
        assert sha(lib) == split['bank']
        cohort = info['tasks'][str(task)]
        assert sorted(split['train_ids']) == cohort['train'] and sorted(split['val_ids']) == cohort['validation']
        label = LABELS / f'task_{task}/labels.json'
        assert sha(label) == proof['assets'][str(label)]
        baseline = OLD / f'task_{task}/trials.jsonl'
        sources += [label, baseline, library_proof, lib]
        windows, bank = exemplars(task, split)
        with np.load(lib, allow_pickle=False) as donors:
            for episode, items in windows.items():
                commands = donors[f'e{episode}_cmd']
                assert all(commands[frame, 6] == -1 for frame in items)
        base = {row['episode']: row for row in map(json.loads, baseline.read_text().splitlines()) if row['arm'] == 'base'}
        support[str(task)] = dict(exemplars=sum(map(len, bank.values())), eligible_roles=len(bank),
                                  base_possible_opens=sum(bool(set(windows.get(row['source'], [])) &
                                                          {item['source'] for item in row['checks']}) for row in base.values()),
                                  validation_episodes=len(base))
    assert sum(row['validation_episodes'] for row in support.values()) == 70
    write(LOCK, dict(sources={str(path): sha(path) for path in sources}, support=support, clean_cases=70,
                     arms=list(ARMS), plus_training_inputs=0, future_observations_as_input=0,
                     minimum_net_vs_each_timed_control=2, minimum_net_vs_original=0, equal_wait_steps=WAIT))
    print('Fixed 70 clean episodes and control budget', support, flush=True)


def execute(env, observation, pose, clock, basis):
    actions, released, reached = [], {}, {}
    while len(actions) < 520:
        packet = clock.packet(pose(observation), len(actions))
        if packet is None:
            break
        packet = packet.copy()
        packet[:, 6] = np.where(packet[:, 6] < .5, 1, -1)
        for action in packet:
            step = len(actions)
            records = clock.checks if clock.arm == 'base' else clock.insertions
            for event in records:
                release_at = event['physical'] + (0 if clock.arm == 'base' else WAIT)
                if step == release_at:
                    assert action[6] == -1
                    released[event['source']] = dict(step=step, goal=event['goal'])
            actions.append(action.copy())
            observation, _, done, _ = env.step(action.tolist())
            success = bool(env.check_success())
            for slot, event in released.items():
                if slot not in reached and env.env._eval_predicate(event['goal']):
                    reached[slot] = step + 1
            if done or success or len(actions) == 520:
                break
        if done or success:
            break
    commands = np.stack(actions)
    goals = {'/'.join(goal): bool(env.env._eval_predicate(goal)) for goal in basis}
    return dict(executed=len(commands), commands=signature(commands), success=int(env.check_success()),
                terminal_goals=goals, checks=clock.checks, holds=clock.insertions,
                released=released, first_success_after_release=reached), commands


def run(task, output):
    import h5py
    from research_week_20261204.scene_registered_demo.run import choose, displacement
    from research_week_20261204.scene_visual.validate import RangeFile, Trace, labels, load, prepare_simulator_logging

    lock = read(LOCK)
    assert all(sha(Path(path)) == digest for path, digest in lock['sources'].items())
    assert lock['arms'] == list(ARMS) and lock['equal_wait_steps'] == WAIT
    fixture()
    directory = output / f'task_{task}'
    directory.mkdir()
    prepare_simulator_logging(directory)
    split, library = load(task)
    windows, bank = exemplars(task, split)
    old_file = OLD / f'task_{task}/trials.jsonl'
    reference = {row['episode']: row for row in map(json.loads, old_file.read_text().splitlines()) if row['arm'] == 'base'}
    points_by_episode = read(LAYOUT)
    spec = labels.checked()['tasks'][str(task)]
    raw = {entry['episode']: entry for entry in spec['records']}
    sys.path.insert(0, str(labels.probe.mine.VENDOR))
    os.environ['LIBERO_CONFIG_PATH'] = str(labels.ROOT / 'phase1/configs/libero')
    from libero.libero.envs.env_wrapper import ControlEnv
    from robosuite.utils.transform_utils import quat2axisangle

    def pose(obs):
        return np.r_[obs['robot0_eef_pos'], quat2axisangle(obs['robot0_eef_quat'].copy()), obs['robot0_gripper_qpos']]

    traces, results = {}, []
    with RangeFile(spec['url'], byte_limit=384*1024**2) as stream, h5py.File(stream, 'r') as database:
        for episode in split['val_ids']:
            assert raw[episode]['split'] == 'validation' and episode not in windows
            layout = points_by_episode[str(episode)]
            assert layout['task'] == task
            points = np.asarray(layout['dino'])
            original = reference[episode]
            episode_record = database['data'][raw[episode]['raw_demo']]
            initial, warmed = episode_record['states'][:2]
            prelude = episode_record['actions'][0]
            xml = episode_record.attrs['model_file']
            if isinstance(xml, bytes):
                xml = xml.decode()
            xml = labels.probe.relocated(xml, (labels.probe.mine.VENDOR / 'libero/libero').resolve())
            for arm in ARMS:
                reused = arm != 'base' and not baseline['checks']
                if reused:
                    result = baseline
                else:
                    random.seed(7)
                    np.random.seed(7)
                    env = ControlEnv(spec['bddl'], has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False)
                    try:
                        env.seed(7)
                        env.reset()
                        env.reset_from_xml_string(xml)
                        env.set_init_state(initial)
                        env.step(prelude.tolist())
                        observation = env.set_init_state(warmed)
                        robot = env.robots[0]
                        robot.controller.update(force=True)
                        hand = pose(observation)
                        data = env.sim.data
                        live = list(map(signature, (env.sim.get_state().flatten(), data.ctrl, data.qacc_warmstart, hand,
                                                    robot.controller.goal_pos, robot.controller.goal_ori,
                                                    robot.gripper.current_action)))
                        assert live == original['initial'], (task, episode, arm, 'start')
                        donor = choose(library, hand, points)
                        assert donor['e'] == original['source']
                        path = donor['pose'][:, :3]
                        warp = displacement(path, np.vstack([path[0], donor['points']]), np.vstack([hand[:3], points]))
                        clock = PlacementPoseClock(donor, warp, windows.get(donor['e'], {}), points, split['names'], bank, arm)
                        result, actions = execute(env, observation, pose, clock, Trace(env).goals)
                    finally:
                        env.close()
                    if arm == 'base':
                        assert all(result[key] == original[key] for key in ('executed', 'success', 'commands')), (task, episode)
                        baseline, original_actions = result, actions
                    else:
                        before = result['holds'][0]['physical']
                        assert before == baseline['checks'][0]['physical']
                        np.testing.assert_array_equal(actions[:before], original_actions[:before])
                    traces[f'e{episode}_{arm}'] = actions
                results.append(dict(task=task, episode=episode, arm=arm, donor=original['source'], reused=reused, **result))
            print('verified paired clean placement', task, episode, [(r['arm'], r['success']) for r in results[-4:]], flush=True)
    assert len(results) == len(split['val_ids']) * len(ARMS)
    archive = directory / 'actions.npz'
    np.savez_compressed(archive, **traces)
    write(directory / 'verified.json', dict(lock=sha(LOCK), task=task, rows=results, action_archive=sha(archive),
                                             new_physical_trials=len(traces), plus_inputs=0))


def report(output):
    lock = read(LOCK)
    data = []
    trials = 0
    sources = {}
    for task in range(10):
        path = output / f'task_{task}' / 'verified.json'
        proof = read(path)
        assert proof['lock'] == sha(LOCK) and proof['task'] == task and proof['plus_inputs'] == 0
        archive = path.with_name('actions.npz')
        assert proof['action_archive'] == sha(archive)
        sources.update({str(path): sha(path), str(archive): proof['action_archive']})
        with np.load(archive, allow_pickle=False) as commands:
            assert len(commands.files) == proof['new_physical_trials']
            for row in proof['rows']:
                key = f"e{row['episode']}_{row['arm']}"
                if not row['reused']:
                    assert signature(commands[key]) == row['commands']
        data.extend(proof['rows'])
        trials += proof['new_physical_trials']
    by_case = defaultdict(dict)
    for row in data:
        key = row['task'], row['episode']
        assert row['arm'] not in by_case[key]
        by_case[key][row['arm']] = row
    assert len(by_case) == lock['clean_cases'] and all(set(rows) == set(ARMS) for rows in by_case.values())
    scores = {arm: sum(rows[arm]['success'] for rows in by_case.values()) for arm in ARMS}
    pairs = {arm: dict(gains=[key for key, rows in by_case.items() if rows['retrieved']['success'] > rows[arm]['success']],
                       losses=[key for key, rows in by_case.items() if rows['retrieved']['success'] < rows[arm]['success']])
             for arm in ARMS[:-1]}
    unopened_gains = [key for key, rows in by_case.items()
                      if rows['retrieved']['success'] > min(rows[arm]['success'] for arm in ARMS[:-1])
                      and any(str(event['source']) not in rows['retrieved']['released'] for event in rows['retrieved']['holds'])]
    works = (not unopened_gains and scores['retrieved'] >= scores['base'] + lock['minimum_net_vs_original']
             and min(scores['retrieved'] - scores[arm] for arm in ('wait', 'source'))
             >= lock['minimum_net_vs_each_timed_control'])
    interventions = {arm: dict(episodes=sum(bool(rows[arm]['holds']) for rows in by_case.values()),
                               actual_releases=sum(len(rows[arm]['released']) for rows in by_case.values()),
                               successful_goal_after_release=sum(len(rows[arm]['first_success_after_release'])
                                                                 for rows in by_case.values())) for arm in ARMS}
    selection = [row for row in data if row['arm'] == 'retrieved'
                 and any(item.get('changed_exemplar', False) for item in row['holds'])]
    receipt = dict(lock=sha(LOCK), unique_clean_episodes=len(by_case), scores=scores, pairs=pairs,
                   distinct_policy_conditions=len(data), actual_clean_trajectories=trials,
                   changed_exemplar_episodes=len(selection), interventions=interventions, passes_clean_gate=works,
                   successes_before_actual_release=unopened_gains,
                   sources=sources, plus_inputs=0, rows=data)
    write(output / 'verified.json', receipt)
    print(scores, 'switched exemplars', len(selection), 'clean gate', works, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('freeze', 'run', 'report'))
    parser.add_argument('output', type=Path, nargs='?')
    parser.add_argument('task', type=int, nargs='?')
    args = parser.parse_args()
    if args.mode == 'run':
        run(args.task, args.output)
    elif args.mode == 'report':
        report(args.output)
    else:
        freeze()
