"""Recover the physical failure stages of paired clean donor disagreements."""

from collections import Counter
import csv
import os
from pathlib import Path
import random
import sys

import h5py
import numpy as np

from research_week_20261204.clean_transfer_rank.features import prepare
from research_week_20261204.scene_retrieval_alignment.full_panel import read, sha, write
from research_week_20261204.scene_retrieval_alignment.mean_only_physics import summarize_goals
from research_week_20261204.scene_visual.validate import RangeFile, labels, load, prepare_simulator_logging
from research_week_20261204.transport_warp.control import load_annotations
from research_week_20261204.transport_warp.validate import Trace, VISION, digest, replay
from .collect import HERE

RESULT = HERE/'clean_7580297'
VALIDATION = HERE/'validation_7580294'


def discordant():
    proof = read(RESULT/'verified.json')
    csv_path = RESULT/'cases.csv'
    assert sha(csv_path)==proof['csv']
    diff = proof['pairs']['nearest']
    wanted = set(diff['wins']) | set(diff['losses'])
    with csv_path.open(newline='') as f:
        rows = [r for r in csv.DictReader(f) if int(r['episode']) in wanted and r['arm'] in ('nearest','donor_prior')]
    assert len(wanted)==12 and len(rows)==24
    return rows


def run(task, out):
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    rows = [r for r in discordant() if int(r['task'])==task]
    assert rows
    dest = out/f'task_{task}'
    dest.mkdir()
    prepare_simulator_logging(dest)
    sys.path.insert(0,str(labels.probe.mine.VENDOR))
    os.environ['LIBERO_CONFIG_PATH'] = str(labels.ROOT/'phase1/configs/libero')
    from libero.libero.envs.env_wrapper import ControlEnv
    from robosuite.utils.transform_utils import quat2axisangle

    def wrist(obs):
        return np.r_[obs['robot0_eef_pos'],quat2axisangle(obs['robot0_eef_quat'].copy()),obs['robot0_gripper_qpos']]

    spec = labels.checked()['tasks'][str(task)]
    records = {r['episode']:r for r in spec['records']}
    split,library = load(task)
    bank = {b['e']:b for b in library}
    annotations,_ = load_annotations(task)
    frozen = VALIDATION/f'task_{task}/verified.json'
    assert sha(frozen)==read(RESULT/'verified.json')['sources'][str(frozen)]
    validated = {g['episode']:g for g in read(frozen)['rows']}
    proposal = VISION/'validation_predictions.json'
    assert sha(proposal)==read(VISION/'verified.json')['assets'][str(proposal)]
    layout = read(proposal)

    measured = []
    with RangeFile(spec['url'],byte_limit=384*1024**2) as stream,h5py.File(stream,'r') as db:
        for row in rows:
            e,d = int(row['episode']),int(row['donor'])
            assert e in split['val_ids'] and d in split['train_ids'] and records[e]['split']=='validation'
            g = db['data'][records[e]['raw_demo']]
            xml = g.attrs['model_file']
            xml = labels.probe.relocated(xml.decode() if isinstance(xml,bytes) else xml,labels.probe.mine.VENDOR/'libero/libero')
            s0,s1 = g['states'][:2]
            random.seed(7)
            np.random.seed(7)
            env = ControlEnv(spec['bddl'],has_renderer=False,has_offscreen_renderer=False,use_camera_obs=False)
            try:
                env.seed(7)
                env.reset()
                env.reset_from_xml_string(xml)
                env.set_init_state(s0)
                env.step(g['actions'][0].tolist())
                obs = env.set_init_state(s1)
                robot = env.robots[0]
                robot.controller.update(force=True)
                current,w = env.sim.data,wrist(obs)
                sig = list(map(digest,(env.sim.get_state().flatten(),current.ctrl,current.qacc_warmstart,w,
                                       robot.controller.goal_pos,robot.controller.goal_ori,robot.gripper.current_action)))
                assert sig==validated[e]['init_sha256']
                contact = Trace(env)
                contact.record(env,None)
                original_step = env.step

                def step(action):
                    result = original_step(action)
                    contact.record(env,bool(action[6]>0))
                    return result

                env.step = step
                assert layout[str(e)]['task']==task
                shift,_ = prepare(bank[d],w,np.asarray(layout[str(e)]['dino']),annotations.get(d,[]))
                actions,success,_,_ = replay(env,obs,wrist,bank[d],shift,np.zeros_like(shift),'base',[])
            finally:
                env.close()
            assert (digest(actions),int(success),len(actions))==(row['action_sha256'],int(row['success']),int(row['steps']))
            trace = dict(subjects=contact.names,movable=contact.movable,goals=contact.goals,
                         samples=contact.samples,subject_bodies=contact.subject_bodies)
            stages = summarize_goals(trace)
            measured.append(dict(task=task,episode=e,arm=row['arm'],donor=d,success=success,steps=len(actions),
                                 action_sha256=row['action_sha256'],goals=stages))
    write(dest/'verified.json',dict(rows=measured,source=sha(RESULT/'verified.json'),plus_training_inputs=0))


def report(out):
    rows = []
    for p in sorted(out.glob('task_*/verified.json')):
        d = read(p)
        assert d['source']==sha(RESULT/'verified.json') and not d['plus_training_inputs']
        rows.extend(d['rows'])
    assert len(rows)==len(discordant())==24
    counts = {arm:dict(Counter(g['stage'] for row in rows if row['arm']==arm for g in row['goals'] if not g['success']))
              for arm in ('nearest','donor_prior')}
    write(out/'verified.json',dict(rows=rows,failed_goals=counts,physical_replays=24,new_scoring_rollouts=0,plus_training_inputs=0))
    print(counts,flush=True)


if __name__=='__main__':
    mode = sys.argv[1]
    if mode=='tasks':
        print('\n'.join(sorted({r['task'] for r in discordant()})))
    elif mode=='summarize':
        report(Path(sys.argv[2]).absolute())
    else:
        run(int(mode),Path(sys.argv[2]).absolute())
