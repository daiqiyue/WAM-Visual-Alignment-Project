"""Train-only object up-axis registration and exact archived replay."""

import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import h5py
import numpy as np
from scipy.spatial.transform import Rotation

from v291_refresh_failure_physics import replay
from v33.common import ROOT, sha, write
from v227_clean_metric_geometry.depth import read
from research_week_20261204.scene_visual.validate import RangeFile, Trace, labels, prepare_simulator_logging
from research_week_20261204.placement_settle.bank import position

HERE=Path(__file__).resolve().parent
W=HERE.parent
LEADS=(16,8,0)


def axis_at(env, trace, name):
    i=trace.names.index(trace.subject_bodies[name])
    assert trace.movable[i]
    u=env.sim.data.body_xmat[trace.bodies[i]].reshape(3,3)[:,2].copy()
    np.testing.assert_allclose(np.linalg.norm(u),1.,rtol=0,atol=1e-9)
    return i,u


def make_pose(obs):
    from robosuite.utils.transform_utils import quat2axisangle
    return np.r_[obs['robot0_eef_pos'],quat2axisangle(obs['robot0_eef_quat'].copy()),obs['robot0_gripper_qpos']]


def train(task, folder):
    from libero.libero.envs.env_wrapper import ControlEnv
    old=W/f'placement_settle/late_labels_7574534/task_{task}/labels.json'
    receipt=read(W/'placement_settle/late_labels_7574534/verified.json')
    assert sha(old)==receipt['assets'][str(old)]
    original=read(old)
    spec=labels.checked()['tasks'][str(task)]
    train_ids=set(original['trained_ids'])
    records={r['episode']:r for r in spec['records']}
    groups={}
    for row in original['rows']:
        e=row['episode']
        assert e in train_ids and records[e]['split']=='train'
        groups.setdefault(e,[]).append(row)
    env=ControlEnv(spec['bddl'],has_renderer=False,has_offscreen_renderer=False,use_camera_obs=False)
    outputs=[]
    env.seed(7)
    env.reset()
    try:
        with RangeFile(spec['url'],byte_limit=384*1024**2) as stream,h5py.File(stream,'r') as db:
            for e,rows in sorted(groups.items()):
                sample=db['data'][records[e]['raw_demo']]
                xml=sample.attrs['model_file']
                if isinstance(xml,bytes):
                    xml=xml.decode()
                env.reset_from_xml_string(labels.probe.relocated(xml,replay.VENDOR/'libero/libero'))
                trace=Trace(env)
                for row in rows:
                    subject=row['goal'][1]
                    frame=row['frame']
                    obs=env.set_init_state(sample['states'][frame+1])
                    hand=make_pose(obs)
                    np.testing.assert_array_equal(hand,row['hand'])
                    np.testing.assert_array_equal(position(env,subject),row['xyz'])
                    i,up=axis_at(env,trace,subject)
                    trace.samples.clear()
                    trace.record(env,None)
                    assert trace.samples[-1][1][i]==3
                    outputs.append(dict(e=e,goal=row['goal'],frame=frame,phase=row['phase'],lead=row['lead'],
                                        up=up.tolist(),gripper_up=Rotation.from_rotvec(hand[3:6]).inv().apply(up).tolist()))
    finally:
        env.close()
    assert len(outputs)==len(original['rows'])
    write(folder/'train.json',dict(rows=outputs,source=sha(old)))
    return outputs,original['rows']


def angle(a,b):
    return float(np.degrees(np.arccos(np.clip(np.dot(a,b),-1.,1.))))


def audit(task, folder, orientation, original):
    from libero.libero.envs.env_wrapper import ControlEnv

    original_by_id={(r['episode'],tuple(r['goal']),r['phase'],r['lead']):r for r in original}
    donor={(r['e'],tuple(r['goal']),r['phase'],r['lead']):r for r in orientation}
    assert original_by_id.keys()==donor.keys()
    pooled={}
    for r in orientation:
        key=(tuple(r['goal']),r['lead'])
        pooled.setdefault(key,[]).append(r)
    reference={}
    for key,group in pooled.items():
        by={}
        for r in group:
            by.setdefault(r['e'],[]).append(r['up'])
        if len(by)>=5:
            axis=np.mean([np.mean(v,axis=0) for v in by.values()],axis=0)
            reference[key]=(axis/np.linalg.norm(axis),len(by))
    index=W/'grasp_aware_retrieval/direct_plan_7573692/plan.json'
    cases=[r for r in read(index)['cases'] if r['bank_task']==task]
    assert len(cases)==4
    proof=read(W/'pregrasp_alignment/error_7575520/verified.json')
    prior_replays={r['case']:r for r in proof['rows']}
    raw_step=ControlEnv.step
    vendor=replay.VENDOR/'libero/libero'
    results=[]
    for item in cases:
        case=item['case']
        name=case['spec']['base_task_name']
        path=Path(item['base'])
        gold=read(path)
        for f,key in [('actions.npy','actions'),('initial_sim_state.npy','initial'),('metadata.json','metadata')]:
            assert sha(path.parent/f)==gold[key]
        assert sha(case['canonical_start_reference'])==case['canonical_reference_sha256']
        actions=np.load(path.parent/'actions.npy')
        shots={}
        for key in donor:
            e,role,phase,lead=key
            k=phase-lead
            if e==gold['source'] and 0<=k<len(actions) and (role,lead) in reference:
                shots.setdefault(k,[]).append(key)
        if not shots:
            prior=prior_replays[case['case_id']]
            assert prior['actions']==gold['actions'] and prior['initial']==gold['initial']
            assert prior['outcome']==gold['success']
            results.append(dict(case=case['case_id'],source=gold['source'],success=gold['success'],
                                actions=gold['actions'],samples=[],reused_exact_replay=True))
            continue
        matched=[]
        seen=0
        trace=None

        def step(env,value):
            nonlocal seen,trace
            result=raw_step(env,value)
            seen+=1
            k=seen-10
            if k not in shots:
                return result
            if trace is None:
                trace=Trace(env)
            trace.samples.clear()
            trace.record(env,None)
            hand=make_pose(result[0])
            for key in shots[k]:
                _,role,phase,lead=key
                _,subject,receiver=role
                g=trace.goals.index(list(role))
                obj,u=axis_at(env,trace,subject)
                local=Rotation.from_rotvec(hand[3:6]).inv().apply(u)
                source=donor[key]
                prior,count=reference[role,lead]
                body=position(env,subject)-position(env,receiver)
                wanted=np.asarray(original_by_id[key]['xyz'])-original_by_id[key]['receiver']
                matched.append(dict(goal=list(role),frame=k,lead=lead,release=phase,up=u.tolist(),
                  donor_axis_error_deg=angle(u,source['up']),median_axis_error_deg=angle(u,prior),
                  donor_gripper_axis_error_deg=angle(local,source['gripper_up']),support=count,
                  position_delta_cm=(100*(body-wanted)).tolist(),held=bool(trace.samples[-1][1][obj]==3),
                  placed_at_snapshot=bool(trace.samples[-1][-1][g]),
                  opens=bool(phase<len(actions) and actions[phase,6]<0)))
            return result

        target=shots[min(shots)][0][1][1]
        entry=dict(case=case,target=target,initial=str(vendor/'init_files/libero_10'/f'{name}.pruned_init'),
                   bddl=str(vendor/'bddl_files/libero_10'/f'{name}.bddl'))
        with TemporaryDirectory() as tmp,patch.object(ControlEnv,'step',step):
            f=Path(tmp)/'trace.json'
            proof=replay.simulate(entry,dict(path=str(path.parent),score=bool(gold['success']),steps=gold['steps'],
                                          action_sha256=gold['actions']),f)
            physical=read(f)
        assert seen==len(actions)+10 and proof['same_recorded_outcome']
        assert len(matched)==sum(map(len,shots.values()))
        for r in matched:
            rid=physical['goals'].index(r['goal'])
            r['placed_at_terminal']=bool(physical['samples'][-1][-1][rid])
        results.append(dict(case=case['case_id'],source=gold['source'],success=gold['success'],
                            actions=gold['actions'],samples=matched,reused_exact_replay=False))
    write(folder/'audit.json',dict(rows=results,input_plan=sha(index),train=sha(folder/'train.json')))
    print(task,len(orientation),sum(len(x['samples']) for x in results),flush=True)


def main(task,out):
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    folder=out/f'task_{task}'
    folder.mkdir()
    prepare_simulator_logging(folder)
    os.environ['LIBERO_CONFIG_PATH']=str(ROOT/'phase1/configs/libero')
    sys.path.insert(0,str(replay.VENDOR))
    up,original=train(task,folder)
    audit(task,folder,up,original)


if __name__=='__main__':
    main(int(sys.argv[1]),Path(sys.argv[2]))
