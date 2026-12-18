"""Screen stage-dependent clean donor selection on independent two-pot starts."""

import json
import os
from pathlib import Path
import random
import sys

import h5py
import numpy as np
from scipy.spatial.transform import Rotation

from v33.common import ROOT, sha, write
from v33.evaluate import array_hash
from v265_clean_fixture_stage.mine import VENDOR
from research_week_20261204.scene_visual.validate import RangeFile, Trace, labels, load, prepare_simulator_logging
from research_week_20261204.scene_visual.commands import commands
from research_week_20261204.scene_registered_demo.run import displacement, choose

HERE = Path(__file__).resolve().parent
W = HERE.parent
TASK = 6
ARMS = ('base','same_local','full_scene','remaining')


def cuts(path, train):
    entries = {}
    receipt = json.loads(path.read_text())
    assert set(receipt['train']) == set(train) and not set(receipt['validation']) & set(train)
    for row in receipt['rows']:
        if row['episode'] not in train:
            continue
        assert row['split'] == 'train'
        targets = {}
        for event in row['events']:
            if event['terminal_placed'] and event['first_placed'] is not None:
                targets.setdefault(event['subject'], event['release'])
        first = targets.get('moka_pot_2')
        second = targets.get('moka_pot_1')
        if first is not None and second is not None:
            start = 8*((first-1+16+7)//8)
            assert start+8 < second-1
            entries[row['episode']] = start
    return entries


def suffix(library, schedule, wrist, points, active, mode, donor):
    if mode == 'same_local':
        return donor
    anchors = np.arange(len(points)) if mode == 'full_scene' else active
    scores = []
    for r in library:
        if r['e'] not in schedule:
            continue
        ref = r['pose'][schedule[r['e']]]
        moving = r['points'][active]-points[active]
        delta_xyz = ref[:3]-moving.mean(axis=0)-wrist[:3]
        angle = (Rotation.from_rotvec(ref[3:6])*Rotation.from_rotvec(wrist[3:6]).inv()).magnitude()
        local = (r['points'][anchors]-ref[:3])-(points[anchors]-wrist[:3])
        score = np.linalg.norm(delta_xyz)+.05*angle+np.sqrt(np.mean(np.sum(local*local,axis=1)))
        scores.append((score,r['e'],r))
    return min(scores,key=lambda x:x[:2])[2]


def rollout(env, obs, pose, library, schedule, points, active, arm):
    start = pose(obs)
    donor = choose(library,start,points)
    part = donor
    x = donor['pose'][:,:3]
    warp = displacement(x,np.vstack([x[0],donor['points']]),np.vstack([start[:3],points]))
    cut = schedule.get(donor['e'])
    switched = False
    k = 0
    actions = []
    sensor = Trace(env)
    first = [p for p in sensor.goals if p[0].lower()=='on' and p[1]=='moka_pot_2'][0]
    first_at_cut = None
    while k < len(part['cmd']) and len(actions)<520:
        live = pose(obs)
        if len(actions)==cut and arm!='base':
            first_at_cut = bool(env.env._eval_predicate(first))
            part = suffix(library,schedule,live,points,active,arm,donor)
            k = schedule[part['e']]
            ref = part['pose'][:,:3]
            warp = displacement(ref,np.vstack([ref[k],part['points'][active]]),
                                np.vstack([live[:3],points[active]]))
            switched = True
        block=commands(part,warp,live,k)
        block[:,6]=np.where(block[:,6]<.5,1,-1)
        terminal=False
        for command in block:
            obs,_,done,_=env.step(command.tolist())
            actions.append(command.copy())
            terminal=done or env.check_success()
            if terminal or len(actions)==520:
                break
        if terminal:
            break
        k+=len(block)
    actions=np.stack(actions)
    predicates={'/'.join(g):bool(env.env._eval_predicate(g)) for g in sensor.goals}
    success=bool(env.check_success())
    assert success==all(predicates.values())
    return dict(first_source=donor['e'],second_source=part['e'],steps=len(actions),success=success,
                cut=cut,changed_warp=switched,first_placed_at_cut=first_at_cut,terminal=predicates,
                commands=array_hash(actions)),actions


def run():
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    out=HERE/f"moka_compose_{os.environ['SLURM_JOB_ID']}"
    out.mkdir()
    prepare_simulator_logging(out)
    os.environ['LIBERO_CONFIG_PATH']=str(ROOT/'phase1/configs/libero')
    sys.path.insert(0,str(VENDOR))
    from libero.libero.envs.env_wrapper import ControlEnv
    from robosuite.utils.transform_utils import quat2axisangle

    def pose(o):
        return np.r_[o['robot0_eef_pos'],quat2axisangle(o['robot0_eef_quat'].copy()),o['robot0_gripper_qpos']]

    split,lib=load(TASK)
    active=np.array([split['names'].index('moka_pot_1'),split['names'].index('flat_stove_1_cook_region')])
    labels_path=HERE/'moka_terminal_7574978/verified.json'
    registered=cuts(labels_path,split['train_ids'])
    assert len(registered)==19
    prediction=W/'scene_visual/GPU_7557977/validation_predictions.json'
    assert sha(prediction)==json.loads((prediction.parent/'verified.json').read_text())['assets'][str(prediction)]
    preds=json.loads(prediction.read_text())
    stable=W/f'scene_visual/stable_7558264/task_{TASK}/reset.jsonl'
    references={r['episode']:r for line in stable.read_text().splitlines() if (r:=json.loads(line))['arm']=='dino'}
    spec=labels.checked()['tasks'][str(TASK)]
    records={r['episode']:r for r in spec['records']}
    table=[]
    with RangeFile(spec['url'],byte_limit=384*1024**2) as stream,h5py.File(stream,'r') as db:
        for e in split['val_ids']:
            record=records[e]
            assert record['split']=='validation' and e not in registered
            raw=db['data'][record['raw_demo']]
            state0,state1=raw['states'][:2]
            warm=raw['actions'][0]
            xml=raw.attrs['model_file']
            if isinstance(xml,bytes):
                xml=xml.decode()
            xml=labels.probe.relocated(xml,VENDOR/'libero/libero')
            points=np.array(preds[str(e)]['dino'])
            assert preds[str(e)]['task']==TASK
            for arm in ARMS:
                random.seed(7)
                np.random.seed(7)
                env=ControlEnv(spec['bddl'],has_renderer=False,has_offscreen_renderer=False,use_camera_obs=False)
                try:
                    env.seed(7)
                    env.reset()
                    env.reset_from_xml_string(xml)
                    env.set_init_state(state0)
                    env.step(warm.tolist())
                    obs=env.set_init_state(state1)
                    robot=env.robots[0]
                    robot.controller.update(force=True)
                    data=env.sim.data
                    initial=(env.sim.get_state().flatten(),data.ctrl,data.qacc_warmstart,pose(obs),
                             robot.controller.goal_pos,robot.controller.goal_ori,robot.gripper.current_action)
                    ref=references[e]
                    assert list(map(array_hash,initial))==ref['start_hashes']
                    result,actions=rollout(env,obs,pose,lib,registered,points,active,arm)
                finally:
                    env.close()
                if arm=='base':
                    assert (result['commands'],result['steps'],result['first_source'],int(result['success']))==(
                        ref['commands'],ref['executed'],ref['source'],ref['success'])
                    base=actions
                elif result['changed_warp']:
                    k=result['cut']
                    np.testing.assert_array_equal(actions[:k],base[:k])
                else:
                    np.testing.assert_array_equal(actions,base)
                table.append(dict(episode=e,arm=arm,**result))
                print(e,arm,result,flush=True)
    scores={a:sum(r['success'] for r in table if r['arm']==a) for a in ARMS}
    assert len(table)==len(ARMS)*len(split['val_ids'])==20
    write(out/'verified.json',dict(rows=table,scores=scores,train_cuts=registered,n=len(split['val_ids']),
                                   new_plus_rollouts=0,sources={str(p):sha(p) for p in (
                                       Path(__file__),HERE/'moka_compose_protocol.md', labels_path,prediction,stable)}))


if __name__=='__main__':
    run()
