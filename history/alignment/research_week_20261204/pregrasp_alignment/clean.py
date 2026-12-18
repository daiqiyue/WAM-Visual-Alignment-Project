"""Run exact paired clean trajectories with the first-grasp alignment."""

import json
import os
from pathlib import Path
import random
import sys

import h5py
import numpy as np

from v33.common import ROOT, sha, write
from v33.evaluate import array_hash
from research_week_20261204.scene_visual.validate import RangeFile, Trace, labels, load, prepare_simulator_logging
from research_week_20261204.scene_registered_demo.run import choose, displacement
from research_week_20261204.scene_visual.commands import commands
from .anchors import ARMS, HERE, W, schedule, remap


def rollout(env, obs, pose, donor, points, event, arm):
    ref=donor['pose'][:,:3]
    origin=pose(obs)[:3]
    shifts=displacement(ref,np.vstack([ref[0],donor['points']]),np.vstack([origin,points]))
    onset,contact=event['onset'],event['contact']
    trace=Trace(env)
    target=event['subject']
    idx=trace.names.index(trace.subject_bodies[target])
    trace.record(env,None)
    routine, adjustment=[],None
    for k in range(min(len(donor['cmd']),520)):
        if k%8==0:
            wrist=pose(obs)
            if arm!='base' and k==onset:
                center=None
                if arm=='visual':
                    center=points[event['role']]
                elif arm=='oracle':
                    center=env.env.object_states_dict[target].get_geom_state()['pos'].copy()
                shifts,adjustment=remap(donor,shifts,event,wrist,center)
            batch=commands(donor,shifts,wrist,k)
            batch[:,6]=np.where(batch[:,6]<.5,1,-1)
        x=batch[k%8]
        routine.append(x.copy())
        obs,_,done,_=env.step(x.tolist())
        trace.record(env,bool(x[6]>0))
        if done or env.check_success():
            break
    a=np.stack(routine)
    end=min(contact+24,len(routine))
    mask=np.array([trace.samples[t][1][idx]==3 and a[t-1,6]>0 for t in range(1,end+1)])
    grasp=np.flatnonzero(np.convolve(mask.astype(int),np.ones(3,int),'valid')==3) if len(mask)>=3 else []
    start=int(grasp[0]+1) if len(grasp) else None
    position=np.array([s[2][idx] for s in trace.samples[:end+1]])
    moved=float(np.max(np.linalg.norm(position[start:]-position[start],axis=1))) if start is not None else 0.
    final={ '/'.join(p): bool(trace.samples[-1][-1][i]) for i,p in enumerate(trace.goals)}
    result=dict(executed=len(routine),success=bool(env.check_success()),commands=array_hash(a),
                source=donor['e'],event=event,stable_contact=start,target_displacement_cm=100*moved,
                acquired=start is not None and moved>=.02,adjustment=adjustment,terminal=final)
    return result,a


def run(task, out):
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    dest=out/f'task_{task}'
    dest.mkdir()
    prepare_simulator_logging(dest)
    os.environ['LIBERO_CONFIG_PATH']=str(ROOT/'phase1/configs/libero')
    sys.path.insert(0,str(labels.probe.mine.VENDOR))
    from libero.libero.envs.env_wrapper import ControlEnv
    from robosuite.utils.transform_utils import quat2axisangle

    def pose(obs):
        return np.r_[obs['robot0_eef_pos'],quat2axisangle(obs['robot0_eef_quat'].copy()),obs['robot0_gripper_qpos']]

    split, library=load(task)
    events=schedule(task,library,split['names'])
    prediction=W/'scene_visual/GPU_7557977/validation_predictions.json'
    assert sha(prediction)==json.loads((prediction.parent/'verified.json').read_text())['assets'][str(prediction)]
    preds=json.loads(prediction.read_text())
    original=W/'scene_visual/stable_7558264'/f'task_{task}/reset.jsonl'
    controls={r['episode']:r for l in original.read_text().splitlines() if (r:=json.loads(l))['arm']=='dino'}
    spec=labels.checked()['tasks'][str(task)]
    raw={r['episode']:r for r in spec['records']}
    table=[]
    with RangeFile(spec['url'],byte_limit=384*1024**2) as stream, h5py.File(stream,'r') as db:
        for eid in split['val_ids']:
            assert eid not in events and raw[eid]['split']=='validation' and preds[str(eid)]['task']==task
            points=np.asarray(preds[str(eid)]['dino'])
            demo=db['data'][raw[eid]['raw_demo']]
            s0,s1=demo['states'][:2]
            warm=demo['actions'][0]
            xml=demo.attrs['model_file']
            if isinstance(xml,bytes):
                xml=xml.decode()
            xml=labels.probe.relocated(xml,labels.probe.mine.VENDOR/'libero/libero')
            gold=controls[eid]
            for arm in ARMS:
                random.seed(7)
                np.random.seed(7)
                env=ControlEnv(spec['bddl'],has_renderer=False,has_offscreen_renderer=False,use_camera_obs=False)
                try:
                    env.seed(7)
                    env.reset()
                    env.reset_from_xml_string(xml)
                    env.set_init_state(s0)
                    env.step(warm.tolist())
                    obs=env.set_init_state(s1)
                    robot=env.robots[0]
                    robot.controller.update(force=True)
                    d=env.sim.data
                    start=(env.sim.get_state().flatten(),d.ctrl,d.qacc_warmstart,pose(obs),
                           robot.controller.goal_pos,robot.controller.goal_ori,robot.gripper.current_action)
                    assert list(map(array_hash,start))==gold['start_hashes'],(task,eid,arm)
                    donor=choose(library,pose(obs),points)
                    assert donor['e']==gold['source']
                    event=events[donor['e']]
                    row,actions=rollout(env,obs,pose,donor,points,event,arm)
                finally:
                    env.close()
                if arm=='base':
                    baseline=actions
                    assert (row['commands'],row['executed'],int(row['success']))==(
                        gold['commands'],gold['executed'],gold['success']), (task,eid,row,gold)
                else:
                    np.testing.assert_array_equal(actions[:event['onset']],baseline[:event['onset']])
                table.append(dict(task=task,episode=eid,arm=arm,**row))
                print(eid,arm,row['success'],row['acquired'],flush=True)
    write(dest/'verified.json',dict(rows=table,task=task,train_schedule=events,validation=split['val_ids'],
                                     sources={str(p):sha(p) for p in (original,prediction,Path(__file__),
                                                                          HERE/'anchors.py',HERE/'protocol.md')}))


if __name__=='__main__':
    run(int(sys.argv[1]),Path(sys.argv[2]))
