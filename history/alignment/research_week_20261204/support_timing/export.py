"""Export causal pre-opening features and support labels from original clean episodes."""

import os
from pathlib import Path
from shutil import copyfile
import sys

import h5py
import numpy as np
from scipy.spatial.transform import Rotation

from research_week_20261204.scene_visual.validate import RangeFile, Trace, labels, prepare_simulator_logging
from research_week_20261204.placement_settle.bank import position
from research_week_20261204.scene_retrieval_alignment.full_panel import read, sha, write

HERE = Path(__file__).resolve().parent
W = HERE.parent
BANK = W/'scene_visual/bank_7557976'
VISION = W/'scene_visual/GPU_7557977'
GOALS = {0: ['on', 'porcelain_mug_1', 'plate_1'],
         6: ['on', 'moka_pot_2', 'flat_stove_1_cook_region']}


def geometry(env, goal, sensor):
    domain, model = env.env, env.sim.model
    _, subject, destination = goal
    receiver_body = getattr(domain.object_states_dict[destination], 'parent_name', destination)
    object_model = {**domain.objects_dict, **domain.fixtures_dict}[receiver_body]
    receiver = {model.geom_name2id(geom) for geom in object_model.contact_geoms}
    target = sensor.names.index(sensor.subject_bodies[subject])
    assert receiver and receiver.isdisjoint(sensor.targets[target])
    return target, sensor.targets[target], receiver


def detail(env, obs, look, goal, sensor, info, pose, frame):
    # The stored demonstration observation at frame k describes states[k+1].
    hand = look(obs)
    target, subject_geoms, receiver_geoms = info
    sensor.samples.clear()
    sensor.record(env, None)
    data = env.sim.data
    touching = any((c.geom1 in subject_geoms and c.geom2 in receiver_geoms)
                   or (c.geom2 in subject_geoms and c.geom1 in receiver_geoms)
                   for c in data.contact[:data.ncon])
    goal_on = bool(env.env._eval_predicate(goal))
    bilateral = sensor.samples[-1][1][target] == 3
    relative = position(env, goal[1])-hand[:3]
    local = Rotation.from_rotvec(hand[3:6]).inv().apply(relative)
    assert frame >= 8
    return dict(hand=hand.tolist(), previous_hand=pose[frame-8].tolist(), bilateral=bilateral,
                receiver_contact=touching, predicate=goal_on,
                support=bool(bilateral and touching and goal_on), held_offset=local.tolist())


def task_rows(task, dest):
    from libero.libero.envs.env_wrapper import ControlEnv
    from robosuite.utils.transform_utils import quat2axisangle

    def look(obs):
        return np.r_[obs['robot0_eef_pos'], quat2axisangle(obs['robot0_eef_quat'].copy()),
                     obs['robot0_gripper_qpos']]

    goal = GOALS[task]
    spec = labels.checked()['tasks'][str(task)]
    conf = BANK/f'task_{task}/verified.json'
    proof = read(conf)
    train, validation = set(proof['train_ids']), set(proof['val_ids'])
    assert train and validation and train.isdisjoint(validation)
    predict = VISION/'validation_predictions.json'
    assert sha(predict) == read(VISION/'verified.json')['assets'][str(predict)]
    estimates = read(predict)
    env = ControlEnv(spec['bddl'], has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False)
    env.seed(7)
    env.reset()
    rows, no_match = [], []
    try:
        with RangeFile(spec['url'], byte_limit=384*1024**2) as stream, h5py.File(stream, 'r') as db:
            for record in spec['records']:
                ep = record['episode']
                if ep not in train | validation:
                    continue
                split = 'train' if ep in train else 'validation'
                assert record['split'] == split
                g = db['data'][record['raw_demo']]
                xml = g.attrs['model_file']
                if isinstance(xml, bytes):
                    xml = xml.decode()
                env.reset_from_xml_string(labels.probe.relocated(xml, labels.probe.mine.VENDOR/'libero/libero'))
                cmd = g['actions'][1:, 6]
                pose = np.c_[g['obs/ee_states'][:], g['obs/gripper_states'][:]][:len(cmd)]
                states = g['states']
                first = look(env.set_init_state(states[1]))
                assert labels.qualified(first, pose[0], spec['limits'])
                observer = Trace(env)
                info = geometry(env, goal, observer)
                receiver = position(env, goal[2]).tolist()
                if split == 'validation':
                    assert estimates[str(ep)]['task'] == task
                    visual = estimates[str(ep)]['dino'][proof['names'].index(goal[2])]
                else:
                    visual = None
                candidates = np.flatnonzero((cmd[:-1]>0) & (cmd[1:]<0))+1
                usable = []
                for opening in candidates:
                    # Mark the recorded target phase using a past-contact check in the demonstration.
                    checks = (opening, opening-4, opening-8)
                    for k in checks:
                        if k < 8 or cmd[k-1] <= 0:
                            continue
                        obs = env.set_init_state(states[k+1])
                        value = detail(env, obs, look, goal, observer, info, pose, k)
                        if value['bilateral']:
                            usable.append(int(opening))
                            break
                if not usable:
                    no_match.append(dict(episode=ep, split=split))
                    continue
                # The first matched release of the intended object, including failed approaches.
                opening = usable[0]
                for frame in range((max(8,opening-32)+7)//8*8, opening+1, 8):
                    if cmd[frame-1] <= 0:
                        continue
                    obs = env.set_init_state(states[frame+1])
                    assert labels.qualified(look(obs), pose[frame], spec['limits'])
                    value = detail(env, obs, look, goal, observer, info, pose, frame)
                    rows.append(dict(task=task, episode=ep, split=split, source=record['raw_demo'],
                                     frame=frame, lead=int(opening-frame), opening=opening,
                                     true_receiver=receiver, visual_receiver=visual, **value))
    finally:
        env.close()
    write(dest/f'task_{task}.json', dict(goal=goal, rows=rows, no_target_release=no_match,
                                        bank_proof=sha(conf), visual_proof=sha(predict)))
    print(task, 'train', len(train), 'validation', len(validation), 'rows',len(rows),
          'positive',sum(row['support'] for row in rows), 'no match',len(no_match),flush=True)


def main(dest, previous_cup=None):
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    dest.mkdir()
    prepare_simulator_logging(dest)
    sys.path.insert(0, str(labels.probe.mine.VENDOR))
    os.environ['LIBERO_CONFIG_PATH'] = str(labels.ROOT/'phase1/configs/libero')
    if previous_cup is None:
        task_rows(0, dest)
    else:
        assert sha(previous_cup) == '8e919ac2158af708d2f840d56bbd118cdd62920d384ddaeef11a133a46f5d0e1'
        retained = read(previous_cup)
        split = BANK/'task_0/verified.json'
        assert retained['bank_proof'] == sha(split)
        assert retained['visual_proof'] == sha(VISION/'validation_predictions.json')
        assert retained['goal'] == GOALS[0]
        proof = read(split)
        for name, key in [('train', 'train_ids'), ('validation', 'val_ids')]:
            covered = {r['episode'] for r in retained['rows']+retained['no_target_release'] if r['split']==name}
            assert covered == set(proof[key])
        copyfile(previous_cup, dest/'task_0.json')
    task_rows(6, dest)
    paths = [dest/f'task_{t}.json' for t in GOALS]
    write(dest/'verified.json', dict(assets={str(p):sha(p) for p in paths}, protocol=sha(HERE/'protocol.md'),
                                     code=sha(Path(__file__)), original_clean=True, plus_training_inputs=0,
                                     reused_task_0=(str(previous_cup) if previous_cup else None)))


if __name__ == '__main__':
    main(*(Path(x).absolute() for x in sys.argv[1:]))
