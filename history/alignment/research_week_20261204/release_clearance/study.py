"""Fit open-gripper clearance from original clean demos and verify physical reuse."""

from argparse import ArgumentParser
from collections import defaultdict
import json
import os
from pathlib import Path
import random
import sys

import numpy as np

from research_week_20261204.camera_geometry_gate.qualify import read, sha, write
from research_week_20261204.placement_pose_retrieval import experiment as previous
from research_week_20261204.placement_pose_retrieval.expanded import TERMINAL
from research_week_20261204.scene_visual.commands import commands

from .controller import ARMS, PACKET, fixture, retreat


HERE = Path(__file__).resolve().parent
LOCK = HERE / 'clean_lock.json'


def fit(task, split, bank, rows):
    episodes, references = {}, defaultdict(list)
    assert {row['episode'] for row in rows} == set(split['train_ids'])
    assert not set(split['train_ids']) & set(split['val_ids'])
    for row in rows:
        episode = row['episode']
        events = sorted(row['qualifying'], key=lambda record: record['phase'])
        if len(events) < 2:
            continue
        first, later = events[:2]
        release = first['phase']
        chunk = (release // PACKET + 1) * PACKET
        end = chunk + PACKET
        action = bank[f'e{episode}_cmd']
        wrist = bank[f'e{episode}_pose']
        assert row['task'] == task and first['release_raw_index'] == release + 1
        assert len(action) == len(wrist) and action[release - 1, 6] == 1 and action[release, 6] == -1
        if (first['goal'][1] == later['goal'][1] or later['phase'] < end or end >= len(wrist)
                or not np.all(action[release:end, 6] == -1)):
            continue
        role = first['goal'][2]
        receiver = bank[f'e{episode}_points'][split['names'].index(role)]
        begin, finish = wrist[[chunk, end], :3] - receiver
        norm = float(np.linalg.norm(begin[:2]))
        data = dict(episode=episode, role=role, start_radius_m=norm, start_height_m=float(begin[2]),
                    end_height_m=float(finish[2]), delta_height_m=float(finish[2] - begin[2]),
                    summed_up_commands=float(action[chunk:end, 2].sum()))
        references[role].append(data)
        episodes[str(episode)] = dict(role=role, chunk=chunk, release=release, first=first['goal'], later=later['goal'])

    supported = {}
    for role, values in references.items():
        if len(values) < 5:
            continue
        x = np.array([row['summed_up_commands'] for row in values])
        y = np.array([row['delta_height_m'] for row in values])
        assert float(x @ x) > 0.
        scale = float(np.clip((x @ y) / (x @ x), 0., .05))
        assert scale > 0.
        supported[role] = dict(radius_m=float(np.quantile([row['start_radius_m'] for row in values], .9)),
                               end_height_m=float(np.median([row['end_height_m'] for row in values])),
                               meters_per_up_command=scale, training_examples=values)
    return dict(supported=supported, events={key: row for key, row in episodes.items() if row['role'] in supported},
                unsupported_roles={role: len(rows) for role, rows in references.items() if role not in supported})


def freeze():
    fixture()
    original = read(previous.LOCK)
    terminal = read(TERMINAL)
    assert terminal['lock'] == sha(TERMINAL.parents[1] / 'terminal_lock_v2.json')
    assert terminal['plus_inputs'] == terminal['new_policy_rollouts'] == original['plus_training_inputs'] == 0
    assert all(sha(Path(path)) == digest for path, digest in original['sources'].items())
    sources = [Path(__file__), HERE / 'controller.py', HERE / 'protocol.md', HERE / 'CLEAN.sbatch',
               previous.LOCK, TERMINAL, previous.MANIFEST, previous.LAYOUT]
    profiles = {}
    for task in range(10):
        folder = previous.LIBRARY / f'task_{task}'
        split = read(folder / 'verified.json')
        src = folder / 'library.npz'
        assert sha(src) == split['bank']
        with np.load(src, allow_pickle=False) as training:
            profile = fit(task, split, training, [row for row in terminal['rows'] if row['task'] == task])
        baseline = previous.OLD / f'task_{task}/trials.jsonl'
        clean_ids = [row for row in map(json.loads, baseline.read_text().splitlines()) if row['arm'] == 'base']
        assert sorted(row['episode'] for row in clean_ids) == sorted(split['val_ids'])
        profile['planned_heldout_donor_coverage'] = sum(str(row['source']) in profile['events'] for row in clean_ids)
        profiles[str(task)] = profile
        sources.extend((src, folder / 'verified.json', baseline))
    write(LOCK, dict(sources=dict(original['sources'], **{str(path): sha(path) for path in sources}),
                     profiles=profiles, parsed_training_episodes=terminal['unique_training_episodes'],
                     used_training_episodes=sum(len(p['events']) for p in profiles.values()),
                     plus_training_inputs=0, expected_clean_episodes=70, arms=list(ARMS),
                     minimum_net_vs_base_and_lift=2, maximum_base_losses=1))
    print('Locked clean clearance', [(t, len(p['events']), p['planned_heldout_donor_coverage']) for t, p in profiles.items()], flush=True)


def evaluate(env, observation, pose, donor, shift, points, split, profile, arm):
    event = profile['events'].get(str(donor['e']))
    receiver = points[split['names'].index(event['role'])] if event else None
    checks, actions, modified = None, [], False
    targets = [event['first'], event['later']] if event else []
    first_reached = [None for target in targets]
    first_lost = [None for target in targets]
    initial = [bool(env.env._eval_predicate(target)) for target in targets]
    at_packet, done = None, False
    for k in range(0, min(520, len(donor['cmd'])), PACKET):
        hand = pose(observation)
        nominal = commands(donor, shift, hand, k)
        used = nominal
        if event and k == event['chunk']:
            lift, clearance, raw_checks = retreat(nominal, hand, receiver, profile['supported'][event['role']])
            checks = dict(step=k, start_position=hand[:3].tolist(), receiver=receiver.tolist(), geometry=raw_checks,
                          lift_possible=not np.array_equal(nominal, lift),
                          clearance_possible=not np.array_equal(nominal, clearance))
            used = {'base': nominal, 'lift': lift, 'clearance': clearance}[arm]
            modified = not np.array_equal(nominal, used)
            at_packet = [bool(env.env._eval_predicate(target)) for target in targets]
        emitted = used.copy()
        emitted[:, 6] = np.where(emitted[:, 6] < .5, 1, -1)
        for action in emitted:
            if len(actions) == 520:
                break
            actions.append(action.copy())
            observation, _, done, _ = env.step(action.tolist())
            for index, target in enumerate(targets):
                met = bool(env.env._eval_predicate(target))
                if met and first_reached[index] is None:
                    first_reached[index] = len(actions)
                if not met and first_reached[index] is not None and first_lost[index] is None:
                    first_lost[index] = len(actions)
            done = done or bool(env.check_success())
            if done:
                break
        if done:
            break
    arr = np.stack(actions)
    if event and len(arr) > event['release']:
        assert arr[event['release'], 6] == -1
    targets_at_end = [bool(env.env._eval_predicate(target)) for target in targets]
    return dict(executed=len(arr), success=int(env.check_success()), commands=previous.signature(arr),
                modified=modified, guide=checks, targets=targets, initially=initial, at_packet=at_packet,
                first_reached=first_reached, first_lost=first_lost, targets_at_end=targets_at_end), arr


def run(task, output):
    import h5py
    from research_week_20261204.scene_registered_demo.run import choose, displacement
    from research_week_20261204.scene_visual.validate import RangeFile, labels, load, prepare_simulator_logging

    plan = read(LOCK)
    assert os.environ['CUDA_VISIBLE_DEVICES'] == ''
    assert all(sha(Path(path)) == value for path, value in plan['sources'].items())
    fixture()
    directory = output / f'task_{task}'
    directory.mkdir()
    prepare_simulator_logging(directory)
    split, bank = load(task)
    profile = plan['profiles'][str(task)]
    reference = {row['episode']: row for row in map(json.loads, (previous.OLD / f'task_{task}/trials.jsonl').read_text().splitlines())
                 if row['arm'] == 'base'}
    location = read(previous.LAYOUT)
    spec = labels.checked()['tasks'][str(task)]
    dataset = {entry['episode']: entry for entry in spec['records']}
    sys.path.insert(0, str(labels.probe.mine.VENDOR))
    os.environ['LIBERO_CONFIG_PATH'] = str(labels.ROOT / 'phase1/configs/libero')
    from libero.libero.envs.env_wrapper import ControlEnv
    from robosuite.utils.transform_utils import quat2axisangle

    def pose(observation):
        return np.r_[observation['robot0_eef_pos'], quat2axisangle(observation['robot0_eef_quat'].copy()),
                     observation['robot0_gripper_qpos']]

    trajectories, rows = {}, []
    with (RangeFile(spec['url'], byte_limit=384*1024**2) as stream, h5py.File(stream, 'r') as db):
        for episode in split['val_ids']:
            source = dataset[episode]
            assert source['split'] == 'validation' and str(episode) not in profile['events']
            raw, layout, original = db['data'][source['raw_demo']], location[str(episode)], reference[episode]
            assert layout['task'] == task
            points = np.asarray(layout['dino'])
            start, warm = raw['states'][:2]
            prelude = raw['actions'][0]
            xml = raw.attrs['model_file']
            if isinstance(xml, bytes):
                xml = xml.decode()
            xml = labels.probe.relocated(xml, (labels.probe.mine.VENDOR / 'libero/libero').resolve())
            for arm in ARMS:
                changed_key = f'{arm}_possible'
                reused = arm != 'base' and (baseline['guide'] is None or not baseline['guide'][changed_key])
                if reused:
                    outcome = baseline
                else:
                    random.seed(7)
                    np.random.seed(7)
                    env = ControlEnv(spec['bddl'], has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False)
                    try:
                        env.seed(7)
                        env.reset()
                        env.reset_from_xml_string(xml)
                        env.set_init_state(start)
                        env.step(prelude.tolist())
                        observed = env.set_init_state(warm)
                        robot = env.robots[0]
                        robot.controller.update(force=True)
                        hand = pose(observed)
                        data = env.sim.data
                        fingerprints = list(map(previous.signature, (env.sim.get_state().flatten(), data.ctrl, data.qacc_warmstart,
                                                                     hand, robot.controller.goal_pos, robot.controller.goal_ori,
                                                                     robot.gripper.current_action)))
                        assert fingerprints == original['initial'], (task, episode, arm, 'initial state')
                        donor = choose(bank, hand, points)
                        assert donor['e'] == original['source']
                        path = donor['pose'][:, :3]
                        shifts = displacement(path, np.vstack([path[0], donor['points']]), np.vstack([hand[:3], points]))
                        outcome, actions = evaluate(env, observed, pose, donor, shifts, points, split, profile, arm)
                    finally:
                        env.close()
                    if arm == 'base':
                        assert all(outcome[key] == original[key] for key in ('executed', 'success', 'commands')), (task, episode)
                        baseline = outcome
                        original_actions = actions
                    else:
                        assert outcome['modified'] and outcome['guide']['step'] == baseline['guide']['step']
                        slot = outcome['guide']['step']
                        np.testing.assert_array_equal(actions[:slot], original_actions[:slot])
                        length = min(PACKET, len(actions) - slot, len(original_actions) - slot)
                        np.testing.assert_array_equal(actions[slot:slot+length, 3:], original_actions[slot:slot+length, 3:])
                    trajectories[f'e{episode}_{arm}'] = actions
                rows.append(dict(task=task, episode=episode, donor=original['source'], arm=arm, reused=reused, **outcome))
            print(task, episode, [(item['arm'], item['success'], item['reused']) for item in rows[-len(ARMS):]], flush=True)
    path = directory / 'actions.npz'
    np.savez_compressed(path, **trajectories)
    write(directory / 'verified.json', dict(lock=sha(LOCK), task=task, rows=rows, archive=sha(path),
                                             actual_trajectories=len(trajectories), plus_training_inputs=0))


def report(output):
    plan = read(LOCK)
    cases, sources, executed = defaultdict(dict), {}, 0
    for task in range(10):
        path = output / f'task_{task}/verified.json'
        data = read(path)
        archive = path.with_name('actions.npz')
        assert data['lock'] == sha(LOCK) and data['archive'] == sha(archive) and data['plus_training_inputs'] == 0
        assert data['task'] == task
        sources.update({str(path): sha(path), str(archive): data['archive']})
        with np.load(archive, allow_pickle=False) as commands_by_case:
            expected = {f"e{row['episode']}_{row['arm']}": row for row in data['rows'] if not row['reused']}
            assert len(expected) == data['actual_trajectories'] and set(expected) == set(commands_by_case.files)
            for name, entry in expected.items():
                assert previous.signature(commands_by_case[name]) == entry['commands']
        executed += data['actual_trajectories']
        for row in data['rows']:
            key, arm = (row['task'], row['episode']), row['arm']
            assert arm not in cases[key]
            cases[key][arm] = row
    assert len(cases) == plan['expected_clean_episodes'] and all(set(rows) == set(ARMS) for rows in cases.values())
    successes = {arm: sum(case[arm]['success'] for case in cases.values()) for arm in ARMS}
    paired = {arm: dict(gains=[key for key, rows in cases.items() if rows['clearance']['success'] > rows[arm]['success']],
                        losses=[key for key, rows in cases.items() if rows['clearance']['success'] < rows[arm]['success']])
              for arm in ('base', 'lift')}
    changed = {arm: sum(case[arm]['modified'] for case in cases.values()) for arm in ARMS}
    reached = sum(case['base']['guide'] is not None for case in cases.values())
    preserve = {arm: sum(bool(case[arm]['targets_at_end'][0]) for case in cases.values()
                         if case[arm]['at_packet'] and case[arm]['at_packet'][0]) for arm in ARMS}
    preserved_denominator = sum(bool(row['base']['at_packet'] and row['base']['at_packet'][0]) for row in cases.values())
    gate = len(paired['base']['losses']) <= plan['maximum_base_losses'] and all(
        successes['clearance'] - successes[arm] >= plan['minimum_net_vs_base_and_lift'] for arm in ('base', 'lift'))
    write(output / 'verified.json', dict(lock=sha(LOCK), sources=sources, case_count=len(cases), actual_trajectories=executed,
                                        baseline_reuses=len(cases) * len(ARMS) - executed, reached_first_packet=reached,
                                        modified=changed, successes=successes, clearance_paired=paired, gate_passed=gate,
                                        first_placement_retained=preserve, first_placement_at_packet=preserved_denominator,
                                        rows=[row for arms in cases.values() for row in arms.values()], plus_training_inputs=0))
    print('Clean clearance', successes, changed, 'first placement retained', preserve, preserved_denominator, 'gate', gate, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('freeze', 'run', 'report'))
    parser.add_argument('output', type=Path, nargs='?')
    parser.add_argument('task', type=int, nargs='?')
    args = parser.parse_args()
    if args.command == 'freeze':
        freeze()
    elif args.command == 'run':
        run(args.task, args.output)
    else:
        report(args.output)
