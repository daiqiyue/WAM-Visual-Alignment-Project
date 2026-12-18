"""Register terminal openings and release geometry in original clean HDF5 states."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import os
import sys

import numpy as np
from scipy.spatial.transform import Rotation

from research_week_20261204.camera_geometry_gate.qualify import read, sha, write
from .experiment import HERE, LABELS, LIBRARY, MANIFEST, WEEK


LOCK = HERE / 'terminal_lock_v2.json'
LEGACY = WEEK / 'release_verification/recovery_7559921'


def opens(gripper):
    changes = np.flatnonzero((gripper[:-1] > 0) & (gripper[1:] < 0)) + 1
    return [(int(k), min(int(k) + 16, len(gripper) - 1,
                         next((j for j in range(int(k) + 1, len(gripper)) if gripper[j] > 0), len(gripper))))
            for k in changes if k >= 4 and k + 4 <= len(gripper)
            and (gripper[k - 4:k] > 0).all() and (gripper[k:k + 4] < 0).all()]


def support_begin(trajectory):
    for first, second in zip(trajectory, trajectory[1:]):
        if first[1] and second[1]:
            return first[0] if all(value for frame, value in trajectory if frame >= first[0]) else None
    return None


def fixture():
    command = np.r_[np.ones(4), -np.ones(5), np.ones(2)]
    assert opens(command) == [(4, 9)]
    assert support_begin([(5, False), (6, True), (7, True)]) == 6
    assert support_begin([(5, True), (6, True), (7, False)]) is None
    assert support_begin([(5, False), (6, True)]) is None


def freeze():
    fixture()
    partition = read(MANIFEST)
    assert partition['original_clean_only'] and partition['plus_rows'] == 0
    parent = HERE / 'terminal_lock.json'
    sources = [Path(__file__), HERE / 'terminal_protocol.md', HERE / 'TERMINAL.sbatch', MANIFEST, parent,
               LEGACY / 'verified.json', LABELS / 'verified.json']
    old_labels = read(LABELS / 'verified.json')
    for task in range(10):
        root = LIBRARY / f'task_{task}'
        proof = read(root / 'verified.json')
        assert sha(root / 'library.npz') == proof['bank']
        assert sorted(proof['train_ids']) == partition['tasks'][str(task)]['train']
        late = LABELS / f'task_{task}/labels.json'
        assert sha(late) == old_labels['assets'][str(late)]
        sources.extend([root / 'verified.json', root / 'library.npz', LEGACY / f'task_{task}/records.json', late])
    write(LOCK, dict(sources={str(path): sha(path) for path in sources}, parent_failed_lock=sha(parent),
                     clean_training_episodes=308, plus_inputs=0, validation_frames=0, new_policy_rollouts=0))
    print('Locked original clean terminal states and matched action streams', sha(LOCK), flush=True)


def run(task, out):
    import h5py
    from research_week_20261204.scene_visual.validate import RangeFile, Trace, labels, prepare_simulator_logging
    from research_week_20261204.placement_settle.bank import position

    lock = read(LOCK)
    assert all(sha(Path(path)) == digest for path, digest in lock['sources'].items())
    assert os.environ['CUDA_VISIBLE_DEVICES'] == ''
    directory = out / f'task_{task}'
    directory.mkdir()
    prepare_simulator_logging(directory)
    partition = read(MANIFEST)['tasks'][str(task)]
    train, heldout = set(partition['train']), set(partition['validation'])
    spec = labels.checked()['tasks'][str(task)]
    sys.path.insert(0, str(labels.probe.mine.VENDOR))
    os.environ['LIBERO_CONFIG_PATH'] = str(labels.ROOT / 'phase1/configs/libero')
    from libero.libero.envs.env_wrapper import ControlEnv
    from robosuite.utils.transform_utils import quat2axisangle

    path = LIBRARY / f'task_{task}' / 'library.npz'
    old = read(LEGACY / f'task_{task}/records.json')
    legacy = {(row['episode'], row['release'], tuple(row['goal'])): row['label'] for row in old['events'] if row['split'] == 'train'}
    env = ControlEnv(spec['bddl'], has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False)
    env.seed(7)
    env.reset()
    rows = []
    try:
        with (
            np.load(path, allow_pickle=False) as bank,
            RangeFile(spec['url'], byte_limit=384*1024**2) as stream,
            h5py.File(stream, 'r') as database,
        ):
            for item in spec['records']:
                episode = item['episode']
                if episode not in train:
                    continue
                assert item['split'] == 'train' and episode not in heldout
                raw = database['data'][item['raw_demo']]
                action = raw['actions'][:]
                state = raw['states']
                registered = bank[f'e{episode}_pose']
                assert len(action) == len(state) == len(registered) + 1
                np.testing.assert_array_equal(action[1:], bank[f'e{episode}_cmd'])
                xml = raw.attrs['model_file']
                if isinstance(xml, bytes):
                    xml = xml.decode()
                env.reset_from_xml_string(labels.probe.relocated(xml, labels.probe.mine.VENDOR / 'libero/libero'))
                trace = Trace(env)
                eligible = [(index, goal, trace.names.index(trace.subject_bodies[goal[1]]))
                            for index, goal in enumerate(trace.goals) if goal[0].lower() in ('on', 'in')
                            and trace.movable[trace.names.index(trace.subject_bodies[goal[1]])]]
                transitions = opens(action[:, 6])
                requested = sorted({frame for start, end in transitions for frame in range(start - 3, end + 1)}
                                   | {len(action) - 1})
                observed = {}
                for frame in requested:
                    observation = env.set_init_state(state[frame])
                    wrist = np.r_[observation['robot0_eef_pos'],
                                  quat2axisangle(observation['robot0_eef_quat'].copy()), observation['robot0_gripper_qpos']]
                    assert labels.qualified(wrist, registered[frame - 1], spec['limits']), (task, episode, frame)
                    trace.samples.clear()
                    trace.record(env, None)
                    observed[frame] = (wrist, trace.samples[-1])
                terminal = observed[len(action) - 1][1][-1]
                poses = {}
                for start, end in transitions:
                    for index, goal, subject in eligible:
                        if not terminal[index] or sum(observed[f][1][1][subject] == 3 for f in range(start - 3, start)) < 2:
                            continue
                        checks = [(f, bool(observed[f][1][-1][index])) for f in range(start + 1, end + 1)]
                        began = support_begin(checks)
                        if began is None:
                            continue
                        env.set_init_state(state[start])
                        wrist = observed[start][0]
                        axis = Rotation.from_rotvec(wrist[3:6])
                        point = position(env, goal[1])
                        receiver = position(env, goal[2])
                        orientation = env.sim.data.body_xmat[trace.bodies[subject]].reshape(3, 3).copy()
                        local = axis.inv().apply(point - wrist[:3])
                        label = legacy.get((episode, start, tuple(goal)))
                        kind = 'legacy_16_step' if label == 'placed' else (
                            'short_recorded_tail' if len(state) - 1 < start + 16 else 'other_terminal_positive')
                        poses[tuple(goal)] = dict(goal=goal, release_raw_index=start, phase=start - 1,
                                                  last_support_checked=end, first_sustained_support=began,
                                                  saved_steps_after_open=len(state) - 1 - start, category=kind,
                                                  earlier_label=label, orientation=wrist[3:6].tolist(),
                                                  grasp_offset=local.tolist(), object_relative=(point - receiver).tolist(),
                                                  object_rotation_in_wrist=(axis.inv().as_matrix() @ orientation).tolist())
                rows.append(dict(episode=episode, raw_demo=item['raw_demo'], task=task, recorded_frames=len(state),
                                 qualifying=list(poses.values())))
                print(task, episode, len(transitions), len(poses), flush=True)
    finally:
        env.close()
    assert {row['episode'] for row in rows} == train and len(rows) == len(train)
    write(directory / 'verified.json', dict(lock=sha(LOCK), rows=rows, plus_inputs=0, validation_frames=0))


def report(out):
    sources, rows = {}, []
    for task in range(10):
        path = out / f'task_{task}/verified.json'
        result = read(path)
        assert result['lock'] == sha(LOCK) and result['plus_inputs'] == result['validation_frames'] == 0
        sources[str(path)] = sha(path)
        rows.extend(result['rows'])
    assert len(rows) == len({row['episode'] for row in rows}) == 308
    counts = Counter(item['category'] for row in rows for item in row['qualifying'])
    roles = Counter((row['task'], '/'.join(item['goal'])) for row in rows for item in row['qualifying'])
    old = Counter((task, '/'.join(item['goal'])) for task in range(10)
                  for item in read(LABELS / f'task_{task}/labels.json')['rows'] if item['lead'] == 0)
    counts_by_role = [dict(task=task, goal=goal, earlier_examples=old[task, goal], registered_terminal=roles[task, goal])
                      for task, goal in sorted(old.keys() | roles.keys())]
    write(out / 'verified.json', dict(lock=sha(LOCK), sources=sources, unique_training_episodes=len(rows),
         event_categories=counts, roles=counts_by_role, earlier_roles_ge_five=sum(n >= 5 for n in old.values()),
         terminal_roles_ge_five=sum(n >= 5 for n in roles.values()), rows=rows, new_policy_rollouts=0, plus_inputs=0))
    print(counts, 'supported roles', sum(n >= 5 for n in old.values()), 'to', sum(n >= 5 for n in roles.values()), flush=True)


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
