"""Compare grasp-aware ranking on held-out clean simulator starts."""
import hashlib
import json
import os
from pathlib import Path
import random
import sys

import h5py
import numpy as np

from research_week_20261204.scene_registered_demo.run import displacement
from research_week_20261204.scene_visual.commands import commands
from research_week_20261204.scene_visual.export import HERE as VISUAL
from research_week_20261204.scene_visual.validate import RangeFile, labels, load, prepare_simulator_logging
from .selection import ARMS, HERE, donor_annotations, rankings, read, sha


def signature(value):
    return hashlib.sha256(np.asarray(value).tobytes()).hexdigest()


def rollout(env, obs, pose_from_obs, donor, start, points):
    initial = np.vstack([donor['pose'][0, :3], donor['points']])
    moved = np.vstack([start[:3], points])
    shifts = displacement(donor['pose'][:, :3], initial, moved)
    actions = []
    for k in range(len(donor['cmd'])):
        if k % 8 == 0:
            packet = commands(donor, shifts, pose_from_obs(obs), k)
            packet[:, 6] = np.where(packet[:, 6] < .5, 1, -1)
        action = packet[k % 8]
        actions.append(action.copy())
        obs, _, done, _ = env.step(action.tolist())
        success = bool(env.check_success())
        if success or done:
            break
    return dict(source=donor['e'], commands=signature(np.stack(actions)),
                executed=len(actions), success=int(success))


def run(t, out):
    lock = read(HERE / 'lock.json')
    assert all(sha(p) == h for p, h in lock['sources'].items())
    dest = out / f'task_{t}'
    dest.mkdir()
    prepare_simulator_logging(dest)
    split, library = load(t)
    names = split['names']
    phases = donor_annotations(t, names, library)
    donors = {v['e']: v for v in library}
    pred_file = VISUAL / 'GPU_7557977/validation_predictions.json'
    assert sha(pred_file) == read(pred_file.parent / 'verified.json')['assets'][str(pred_file)]
    predictions = read(pred_file)
    stable = VISUAL / 'stable_7558264' / f'task_{t}/reset.jsonl'
    baseline = {r['episode']: r for line in stable.read_text().splitlines()
                if (r := json.loads(line))['arm'] == 'dino'}
    spec = labels.checked()['tasks'][str(t)]
    raw = {r['episode']: r for r in spec['records']}
    sys.path.insert(0, str(labels.probe.mine.VENDOR))
    os.environ['LIBERO_CONFIG_PATH'] = str(labels.ROOT / 'phase1/configs/libero')
    from libero.libero.envs.env_wrapper import ControlEnv
    from robosuite.utils.transform_utils import quat2axisangle

    def pose(obs):
        return np.r_[obs['robot0_eef_pos'], quat2axisangle(obs['robot0_eef_quat'].copy()),
                     obs['robot0_gripper_qpos']]

    with RangeFile(spec['url'], byte_limit=384*1024**2) as stream, h5py.File(stream, 'r') as db:
        for i, e in enumerate(split['val_ids']):
            assert raw[e]['split'] == 'validation' and e not in donors
            assert predictions[str(e)]['task'] == t
            points = np.asarray(predictions[str(e)]['dino'])
            demo = db['data'][raw[e]['raw_demo']]
            s0, s1 = demo['states'][:2]
            warm = demo['actions'][0]
            xml = demo.attrs['model_file']
            if isinstance(xml, bytes):
                xml = xml.decode()
            xml = labels.probe.relocated(xml, (labels.probe.mine.VENDOR / 'libero/libero').resolve())
            gold = baseline[e]
            cached = {gold['source']: {k: gold[k] for k in ('source', 'commands', 'executed', 'success')}}
            choices = None
            for arm in ARMS:
                if choices is not None and choices[arm] in cached:
                    result = cached[choices[arm]]
                    origin = 'existing_baseline' if choices[arm] == gold['source'] else 'same_trial'
                else:
                    random.seed(7)
                    np.random.seed(7)
                    env = ControlEnv(spec['bddl'], has_renderer=False, has_offscreen_renderer=False,
                                     use_camera_obs=False)
                    try:
                        env.seed(7)
                        env.reset()
                        env.reset_from_xml_string(xml)
                        env.set_init_state(s0)
                        env.step(warm.tolist())
                        obs = env.set_init_state(s1)
                        robot = env.robots[0]
                        robot.controller.update(force=True)
                        start = pose(obs)
                        d = env.sim.data
                        initial = list(map(signature, (env.sim.get_state().flatten(), d.ctrl,
                            d.qacc_warmstart, start, robot.controller.goal_pos, robot.controller.goal_ori,
                            robot.gripper.current_action)))
                        assert initial == gold['start_hashes'], (t, e, arm)
                        if choices is None:
                            choices, scores = rankings(library, phases, start, points)
                            assert choices['geometry'] == gold['source']
                            (dest / f'episode_{e}_scores.json').write_text(json.dumps(scores))
                        donor = choices[arm]
                        if arm == 'geometry' and i:
                            result = cached[donor]
                            origin = 'existing_baseline'
                        else:
                            result = rollout(env, obs, pose, donors[donor], start, points)
                            if donor in cached:
                                assert result == cached[donor]
                            cached[donor] = result
                            origin = 'executed'
                    finally:
                        env.close()
                with (dest / 'trials.jsonl').open('a') as f:
                    f.write(json.dumps(dict(task=t, episode=e, arm=arm, initial=gold['start_hashes'],
                                            record=origin, **result)) + '\n')
    print('complete', t, len(baseline), flush=True)


if __name__ == '__main__':
    run(int(sys.argv[1]), Path(sys.argv[2]))
