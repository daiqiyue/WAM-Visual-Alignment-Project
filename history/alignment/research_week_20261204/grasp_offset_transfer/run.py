"""Paired clean-physics test of a single captured hand-to-object offset."""
from collections import deque
import hashlib
import json
import os
from pathlib import Path
import random
import sys

import h5py
import numpy as np
from scipy.spatial.transform import Rotation

from research_week_20261204.scene_visual.commands import commands
from research_week_20261204.scene_visual.export import HERE as VISUAL
from research_week_20261204.scene_visual.validate import (
    RangeFile, Trace, labels, load, prepare_simulator_logging,
)
from research_week_20261204.scene_registered_demo.run import choose, displacement
from research_week_20261204.grasp_handoff.model import read, sha
from .bank import local

HERE = Path(__file__).resolve().parent


def object_position(env, name):
    return np.asarray(env.env.object_states_dict[name].get_geom_state()['pos']).copy()


def apply_correction(packet, donor, shifts, hand, k, event, delta):
    """Shift the nominal gripper target without changing rotation or closure."""
    reference_error = donor['pose'][k, :3] + shifts[k] - hand[:3]
    start = max(k, event['start'])
    stop = min(k + len(packet), event['end'])
    if stop <= start:
        return
    length = np.linalg.norm(delta)
    clipped = delta * min(1.0, .03 / length) if length else delta
    j = np.arange(start, stop)
    ramp = np.minimum(1.0, (j - event['start'] + 1) / 16)
    offset = Rotation.from_rotvec(donor['pose'][j, 3:6]).apply(clipped)
    feedback = np.clip(5 * (reference_error - ramp[:, None] * offset), -.4, .4)
    packet[j - k, :3] = np.clip(donor['cmd'][j, :3] + feedback, -1, 1)


def rollout(env, obs, pose, donor, shifts, events, arm, capture_callback=None):
    trace = Trace(env)
    indices = {event['start']: trace.names.index(trace.subject_bodies[event['subject']])
               for event in events}
    history = {k: deque(maxlen=8) for k in indices}
    captured, releases, executed = {}, {}, []
    active = None
    success = False
    for k in range(len(donor['cmd'])):
        observed = [event for event in events if event['start'] - 7 <= k <= event['start']]
        if observed:
            trace.samples.clear()
            trace.record(env, None)
            for event in observed:
                start = event['start']
                recent = history[start]
                recent.append(trace.samples[-1][1][indices[start]] == 3)
                flags = list(recent)
                if k == start and any(all(flags[i:i + 3]) for i in range(len(flags) - 2)):
                    capture_pose = pose(obs)
                    observed_local = local(capture_pose, object_position(env, event['subject']))
                    delta = observed_local - np.asarray(event['local'])
                    captured[event['end']] = dict(local=observed_local.tolist(), delta=delta.tolist())
                    if capture_callback is not None:
                        capture_callback(event, env, capture_pose, captured[event['end']])
                    active = (event, delta)
        for event in events:
            if k != event['end'] or k not in captured:
                continue
            hand = pose(obs)
            obj = object_position(env, event['subject'])
            target = object_position(env, event['target'])
            rotation = Rotation.from_rotvec(hand[3:6])
            actual = obj - hand[:3]
            predicted = rotation.apply(captured[k]['local'])
            nominal = rotation.apply(event['local'])
            releases[k] = dict(
                goal=event['goal'],
                destination_xy_cm=float(100 * np.linalg.norm((obj - target)[:2] - event['release_xy'])),
                live_prediction_xy_cm=float(100 * np.linalg.norm((predicted - actual)[:2])),
                donor_prediction_xy_cm=float(100 * np.linalg.norm((nominal - actual)[:2])),
                live_prediction_xyz_cm=float(100 * np.linalg.norm(predicted - actual)),
                donor_prediction_xyz_cm=float(100 * np.linalg.norm(nominal - actual)),
            )
        if k % 8 == 0:
            hand = pose(obs)
            packet = commands(donor, shifts, hand, k)
            packet[:, 6] = np.where(packet[:, 6] < .5, 1, -1)
            if arm == 'offset' and active:
                apply_correction(packet, donor, shifts, hand, k, *active)
        current = packet[k % 8]
        executed.append(current.copy())
        obs, _, done, _ = env.step(current.tolist())
        success = bool(env.check_success())
        if done or success:
            break
    signature = hashlib.sha256(np.stack(executed).tobytes()).hexdigest()
    return dict(executed=len(executed), success=int(success), commands=signature,
                captured=captured, releases=releases)


def run(task, out, bank, capture_callback=None, arms=('base', 'offset')):
    dest = out / f'task_{task}'
    dest.mkdir()
    prepare_simulator_logging(dest)
    split, donors = load(task)
    stable = VISUAL / 'stable_7558264'
    receipt = read(stable / 'verified.json')
    assert receipt['eligible_for_development'] is False
    base = {v['episode']: v for line in (stable / f'task_{task}/reset.jsonl').read_text().splitlines()
            if (v := json.loads(line))['arm'] == 'dino'}

    prediction_proof, = VISUAL.glob('GPU_*/verified.json')
    prediction_file = prediction_proof.parent / 'validation_predictions.json'
    assert sha(prediction_file) == read(prediction_proof)['assets'][str(prediction_file)]
    predictions = read(prediction_file)
    bank_proof = read(bank / 'verified.json')
    bank_file = bank / f'task_{task}/records.json'
    assert bank_proof['protocol'] == sha(HERE / 'protocol.md')
    assert sha(bank_file) == bank_proof['assets'][str(bank_file)]
    training = read(bank_file)
    assert training['train_ids'] == split['train_ids']
    table = training['records']
    spec = labels.checked()['tasks'][str(task)]
    raw = {r['episode']: r for r in spec['records']}

    sys.path.insert(0, str(labels.probe.mine.VENDOR))
    os.environ['LIBERO_CONFIG_PATH'] = str(labels.ROOT / 'phase1/configs/libero')
    from libero.libero.envs.env_wrapper import ControlEnv
    from robosuite.utils.transform_utils import quat2axisangle

    def pose(obs):
        return np.r_[obs['robot0_eef_pos'], quat2axisangle(obs['robot0_eef_quat'].copy()),
                     obs['robot0_gripper_qpos']]

    with RangeFile(spec['url'], byte_limit=384 * 1024**2) as stream, h5py.File(stream, 'r') as db:
        for episode in split['val_ids']:
            source = raw[episode]
            assert source['split'] == 'validation' and episode not in training['train_ids']
            demo = db['data'][source['raw_demo']]
            state0, state1 = demo['states'][:2]
            warm = demo['actions'][0]
            xml = demo.attrs['model_file']
            if isinstance(xml, bytes):
                xml = xml.decode()
            xml = labels.probe.relocated(xml, (labels.probe.mine.VENDOR / 'libero/libero').resolve())
            assert predictions[str(episode)]['task'] == task
            points = np.array(predictions[str(episode)]['dino'])
            gold = base[episode]
            for arm in arms:
                random.seed(7)
                np.random.seed(7)
                env = ControlEnv(spec['bddl'], has_renderer=False, has_offscreen_renderer=False,
                                 use_camera_obs=False)
                try:
                    env.seed(7)
                    env.reset()
                    env.reset_from_xml_string(xml)
                    env.set_init_state(state0)
                    env.step(warm.tolist())
                    obs = env.set_init_state(state1)
                    robot = env.robots[0]
                    robot.controller.update(force=True)
                    initial_pose = pose(obs)
                    data = env.sim.data
                    arrays = [env.sim.get_state().flatten(), data.ctrl, data.qacc_warmstart,
                              initial_pose, robot.controller.goal_pos, robot.controller.goal_ori,
                              robot.gripper.current_action]
                    initial = [hashlib.sha256(np.asarray(x).tobytes()).hexdigest() for x in arrays]
                    assert initial == gold['start_hashes'], (task, episode, arm)
                    donor = choose(donors, initial_pose, points)
                    assert donor['e'] == gold['source']
                    shifts = displacement(donor['pose'][:, :3], np.vstack([donor['pose'][0, :3], donor['points']]),
                                          np.vstack([initial_pose[:3], points]))
                    events = table.get(str(donor['e']), [])
                    save_capture = None
                    if capture_callback is not None:
                        def save_capture(event, env, p, measurement):
                            capture_callback(episode, event, env, p, measurement)
                    result = rollout(env, obs, pose, donor, shifts, events, arm, save_capture)
                    if arm == 'base':
                        assert all(result[k] == gold[k] for k in ('commands', 'executed', 'success'))
                finally:
                    env.close()
                with (dest / 'audit.jsonl').open('a') as log:
                    record = dict(task=task, episode=episode, arm=arm, source=donor['e'],
                                  initial=initial, available=len(events), **result)
                    log.write(json.dumps(record) + '\n')


if __name__ == '__main__':
    run(int(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
