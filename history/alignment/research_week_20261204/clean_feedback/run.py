"""Change only the freshness of hand feedback in the frozen retrieval controller."""

from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import sys

import numpy as np
from scipy.spatial.transform import Rotation

from research_week_20261204.scene_visual.commands import commands


HERE = Path(__file__).resolve().parent
WORK = HERE.parent
ROOT = WORK.parents[1]
VISUAL = WORK / 'scene_visual'
BANK = VISUAL / 'bank_7557976'
REFERENCE = VISUAL / 'stable_7558264'
PREDICTIONS = VISUAL / 'GPU_7557977' / 'validation_predictions.json'
LOCK = HERE / 'execution.json'
STRIDES = (8, 1)


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def action_hash(array):
    return sha256(np.asarray(array).tobytes()).hexdigest()


def write(path, data):
    with path.open('x') as stream:
        json.dump(data, stream, indent=2)
        stream.write('\n')


def freeze():
    files = [HERE / name for name in ('run.py', 'CPU.sbatch', 'protocol.md')]
    files.extend((PREDICTIONS, PREDICTIONS.with_name('verified.json'), REFERENCE / 'paired_audit.json',
                  VISUAL / 'commands.py', VISUAL / 'validate.py', WORK / 'scene_registered_demo' / 'run.py',
                  ROOT / 'alignment' / 'v318_original_grasp_events' / 'plan.json'))
    episodes = {}
    train = set()
    for task in range(10):
        bank = BANK / f'task_{task}' / 'verified.json'
        files.extend((bank, REFERENCE / f'task_{task}' / 'reset.jsonl'))
        split = read(bank)
        episodes[str(task)] = split['val_ids']
        train.update(split['train_ids'])
    validation = [episode for group in episodes.values() for episode in group]
    assert len(train) == 308 and len(validation) == len(set(validation)) == 70
    assert train.isdisjoint(validation)
    assert digest(PREDICTIONS) == read(PREDICTIONS.with_name('verified.json'))['assets'][str(PREDICTIONS)]
    write(LOCK, dict(sources={str(f.relative_to(ROOT)): digest(f) for f in files}, episodes=episodes,
                     stride=list(STRIDES), seed=7, original_train_episodes=308, plus_training_inputs=0,
                     gate=dict(min_net=4, max_losses=2, min_tracking_tasks=6)))


def locked():
    plan = read(LOCK)
    assert plan['stride'] == list(STRIDES) and plan['plus_training_inputs'] == 0
    assert all(digest(ROOT / name) == expected for name, expected in plan['sources'].items())
    return plan


def track(env, obs, wrist, donor, shifts, stride):
    trajectory = []
    errors = []
    targets = donor['pose'][:len(donor['cmd'])]
    assert len(targets) == len(donor['cmd']) > 0
    rotations = Rotation.from_rotvec(targets[:, 3:6])
    for index, target in enumerate(targets):
        now = wrist(obs)
        errors.append((np.linalg.norm(target[:3] + shifts[index] - now[:3]),
                       (rotations[index] * Rotation.from_rotvec(now[3:6]).inv()).magnitude()))
        if index % stride == 0:
            packet = commands(donor, shifts, now, index)
            packet[:, 6] = np.where(packet[:, 6] < .5, 1, -1)
        action = packet[index % stride].copy()
        assert action[6] == donor['cmd'][index, 6]
        trajectory.append(action)
        obs, _, done, _ = env.step(action.tolist())
        success = bool(env.check_success())
        if done or success:
            break
    return np.stack(trajectory), np.asarray(errors), success


def run(task, out, smoke):
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    plan = locked()
    import h5py
    from research_week_20261204.scene_registered_demo.run import choose, displacement
    from research_week_20261204.scene_visual.validate import RangeFile, labels, load, prepare_simulator_logging

    dest = out / f'task_{task}'
    dest.mkdir()
    prepare_simulator_logging(dest)
    sys.path.insert(0, str(labels.probe.mine.VENDOR))
    os.environ['LIBERO_CONFIG_PATH'] = str(labels.ROOT / 'phase1/configs/libero')
    from libero.libero.envs.env_wrapper import ControlEnv
    from robosuite.utils.transform_utils import quat2axisangle

    def wrist(obs):
        return np.r_[obs['robot0_eef_pos'], quat2axisangle(obs['robot0_eef_quat'].copy()),
                     obs['robot0_gripper_qpos']]

    split, bank = load(task)
    episodes = plan['episodes'][str(task)]
    assert episodes == split['val_ids']
    if smoke:
        assert task == 0
        episodes = episodes[:1]
    guesses = read(PREDICTIONS)
    archive = REFERENCE / f'task_{task}' / 'reset.jsonl'
    refs = {row['episode']: row for row in map(json.loads, archive.read_text().splitlines()) if row['arm'] == 'dino'}
    task_spec = labels.checked()['tasks'][str(task)]
    demos = {row['episode']: row for row in task_spec['records']}
    trials = []
    traces = {}
    with RangeFile(task_spec['url'], byte_limit=384 * 1024**2) as stream, h5py.File(stream, 'r') as data:
        for episode in episodes:
            original = refs[episode]
            demo = demos[episode]
            image = guesses[str(episode)]
            assert demo['split'] == 'validation' and image['task'] == task
            record = data['data'][demo['raw_demo']]
            xml = record.attrs['model_file']
            if isinstance(xml, bytes):
                xml = xml.decode()
            xml = labels.probe.relocated(xml, labels.probe.mine.VENDOR / 'libero/libero')
            state0, state1 = record['states'][:2]
            warm = record['actions'][0]
            arms = {}
            for stride in STRIDES:
                random.seed(7)
                np.random.seed(7)
                env = ControlEnv(task_spec['bddl'], has_renderer=False, has_offscreen_renderer=False,
                                 use_camera_obs=False)
                try:
                    env.seed(7)
                    env.reset()
                    env.reset_from_xml_string(xml)
                    env.set_init_state(state0)
                    env.step(warm.tolist())
                    obs = env.set_init_state(state1)
                    robot = env.robots[0]
                    controller = robot.controller
                    controller.update(force=True)
                    start = wrist(obs)
                    sim = env.sim
                    initial = list(map(action_hash, (sim.get_state().flatten(), sim.data.ctrl,
                                   sim.data.qacc_warmstart, start, controller.goal_pos, controller.goal_ori,
                                   robot.gripper.current_action)))
                    assert initial == original['start_hashes'], (task, episode, stride, initial)
                    layout = np.asarray(image['dino'])
                    donor = choose(bank, start, layout)
                    assert donor['e'] == original['source']
                    path = donor['pose'][:, :3]
                    shifts = displacement(path, np.vstack([path[0], donor['points']]), np.vstack([start[:3], layout]))
                    values, errors, success = track(env, obs, wrist, donor, shifts, stride)
                finally:
                    env.close()
                values_hash = action_hash(values)
                if stride == 8:
                    assert (values_hash, len(values), success) == (
                        original['commands'], original['executed'], bool(original['success'])), (task, episode)
                arms[stride] = (values, errors, success)
                traces[f'{episode}_{stride}_actions'] = values
                traces[f'{episode}_{stride}_errors'] = errors
            base, fresh = (arms[stride] for stride in STRIDES)
            window = min(len(base[0]), len(fresh[0]))
            np.testing.assert_array_equal(base[0][0], fresh[0][0])
            np.testing.assert_array_equal(base[0][:window, 6], fresh[0][:window, 6])
            trials.append(dict(task=task, episode=episode, donor=original['source'], initial=initial,
                               prefix=window, base_success=base[2], fresh_success=fresh[2],
                               base_steps=len(base[0]), fresh_steps=len(fresh[0]),
                               base_error=base[1][:window].mean(0).tolist(),
                               fresh_error=fresh[1][:window].mean(0).tolist()))
            print(trials[-1], flush=True)
    output = dest / 'actions_and_tracking.npz'
    np.savez_compressed(output, **traces)
    write(dest / 'verified.json', dict(trials=trials, arrays=digest(output), plan=digest(LOCK), smoke=smoke))


def summarize(out):
    plan = locked()
    rows = []
    tasks = {}
    sources = {}
    for task, episodes in plan['episodes'].items():
        parent = out / f'task_{task}'
        path = parent / 'verified.json'
        data = read(path)
        assert not data['smoke'] and data['plan'] == digest(LOCK)
        assert data['arrays'] == digest(parent / 'actions_and_tracking.npz')
        assert [item['episode'] for item in data['trials']] == episodes
        assert all(item['task'] == int(task) for item in data['trials'])
        rows.extend(data['trials'])
        tasks[int(task)] = data['trials']
        sources[str(path)] = digest(path)
    assert len(rows) == 70
    gains = sum(row['fresh_success'] and not row['base_success'] for row in rows)
    losses = sum(row['base_success'] and not row['fresh_success'] for row in rows)
    tracking = {task: np.mean([np.subtract(row['fresh_error'], row['base_error']) for row in group], 0).tolist()
                for task, group in tasks.items()}
    improved = sum(error[0] < 0 for error in tracking.values())
    base = sum(row['base_success'] for row in rows)
    fresh = sum(row['fresh_success'] for row in rows)
    assert base == 53 and fresh - base == gains - losses
    gate = plan['gate']
    result = dict(base=base, fresh=fresh, gains=gains, losses=losses, tracking_diff_by_task=tracking,
                  tracking_tasks_improved=improved, trajectories=2 * len(rows), sources=sources,
                  advance=gains - losses >= gate['min_net'] and losses <= gate['max_losses']
                  and improved >= gate['min_tracking_tasks'], plus_training_inputs=0)
    write(out / 'verified.json', dict(result, trials=rows))
    print(result, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('freeze', 'smoke', 'run', 'summary'))
    parser.add_argument('--task', type=int, choices=range(10))
    parser.add_argument('--out', type=Path)
    opts = parser.parse_args()
    if opts.mode == 'freeze':
        freeze()
    elif opts.mode == 'summary':
        summarize(opts.out)
    else:
        run(opts.task, opts.out, opts.mode == 'smoke')
