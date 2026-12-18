"""Verify all four porcelain-mug failures at the separately registered carry boundary."""

import csv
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
from simulator_logging import prepare_simulator_logging
from research_week_20261204.scene_visual.validate import RangeFile, Trace, labels, load
from research_week_20261204.placement_settle.bank import position
from .measure import HERE, W, axis_at, make_pose, angle

SUBJECT='porcelain_mug_1'
DESTINATION='plate_1'


def snapshot(env, trace, observation):
    trace.samples.clear()
    trace.record(env,None)
    i,up=axis_at(env,trace,SUBJECT)
    relative=position(env,SUBJECT)-position(env,DESTINATION)
    hand=make_pose(observation)
    j=trace.goals.index(['on',SUBJECT,DESTINATION])
    return dict(up=up.tolist(),pos_relative=relative.tolist(),
                up_from_wrist=Rotation.from_rotvec(hand[3:6]).inv().apply(up).tolist(),
                held=bool(trace.samples[-1][1][i]==3),placed=bool(trace.samples[-1][-1][j]))


def run():
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    out=HERE/f"mug_followup_{os.environ['SLURM_JOB_ID']}"
    out.mkdir()
    prepare_simulator_logging(out)
    os.environ['LIBERO_CONFIG_PATH']=str(ROOT/'phase1/configs/libero')
    sys.path.insert(0,str(replay.VENDOR))
    from libero.libero.envs.env_wrapper import ControlEnv

    plan=W/'grasp_aware_retrieval/direct_plan_7573692/plan.json'
    events=W/'carry_tracking/audit_7574150/events.csv'
    proof=read(events.parent/'verified.json')
    assert sha(events)==proof['checksum']
    with events.open(newline='') as f:
        by_case={r['case']:r for r in csv.DictReader(f) if '_t04_' in r['case'] and
                 r['arm']=='base' and r['target']==SUBJECT}
    assert len(by_case)==4
    spec=labels.checked()['tasks']['0']
    split,library=load(0)
    bank={r['e']:r for r in library}
    wave={(int(r['donor']),int(r['release'])) for r in by_case.values()}
    source={}
    env=ControlEnv(spec['bddl'],has_renderer=False,has_offscreen_renderer=False,use_camera_obs=False)
    env.seed(7)
    env.reset()
    try:
        with RangeFile(spec['url'],byte_limit=384*1024**2) as stream,h5py.File(stream,'r') as h5:
            for e,k in sorted(wave):
                rec,=(r for r in spec['records'] if r['episode']==e)
                assert rec['split']=='train' and e in split['train_ids'] and bank[e]['cmd'][k,6]<0
                data=h5['data'][rec['raw_demo']]
                xml=data.attrs['model_file']
                if isinstance(xml,bytes):
                    xml=xml.decode()
                env.reset_from_xml_string(labels.probe.relocated(xml,replay.VENDOR/'libero/libero'))
                trace=Trace(env)
                pose=env.set_init_state(data['states'][k+1])
                raw=np.r_[data['obs/ee_states'][k],data['obs/gripper_states'][k]]
                assert labels.qualified(make_pose(pose),raw,spec['limits'])
                source[e,k]=snapshot(env,trace,pose)
    finally:
        env.close()
    vendor=replay.VENDOR/'libero/libero'
    raw_step=ControlEnv.step
    results=[]
    for entry in read(plan)['cases']:
        c=entry['case']
        cid=c['case_id']
        if cid not in by_case:
            continue
        assert entry['bank_task']==0
        p=Path(entry['base'])
        gold=read(p)
        e,k=int(by_case[cid]['donor']),int(by_case[cid]['release'])
        assert gold['source']==e and not gold['success']
        source_pose=source[e,k]
        assert sha(p.parent/'actions.npy')==gold['actions'] and sha(p.parent/'metadata.json')==gold['metadata']
        assert np.load(p.parent/'actions.npy')[k,6]==-1
        samples={}
        seen=0
        trace=None

        def step(env,cmd):
            nonlocal seen,trace
            result=raw_step(env,cmd)
            seen+=1
            if seen-10 in (k-8,k,k+8,k+16):
                if trace is None:
                    trace=Trace(env)
                pose=snapshot(env,trace,result[0])
                samples[seen-10]=dict(**pose,tilt_difference_deg=angle(pose['up'],source_pose['up']),
                    tilt_from_wrist_deg=angle(pose['up_from_wrist'],source_pose['up_from_wrist']),
                    xyz_delta_cm=(100*(np.asarray(pose['pos_relative'])-source_pose['pos_relative'])).tolist())
            return result

        name=c['spec']['base_task_name']
        info=dict(case=c,target=SUBJECT,initial=str(vendor/'init_files/libero_10'/f'{name}.pruned_init'),
                  bddl=str(vendor/'bddl_files/libero_10'/f'{name}.bddl'))
        with TemporaryDirectory() as tmp,patch.object(ControlEnv,'step',step):
            f=Path(tmp)/'physics.json'
            checked=replay.simulate(info,dict(path=str(p.parent),score=False,steps=gold['steps'],
                                             action_sha256=gold['actions']),f)
        assert checked['same_recorded_outcome'] and seen==gold['steps']+10
        assert samples[k]['held'] and set(samples)=={k-8,k,k+8,k+16}
        results.append(dict(case=cid,donor=e,release=k,clean_pose=source_pose,samples=samples,actions=gold['actions']))
        print(cid,k,samples[k],flush=True)
    assert len(results)==4
    write(out/'verified.json',dict(rows=results,new_policy_rollouts=0,role=[SUBJECT,DESTINATION],
          evidence={str(p):sha(p) for p in (plan,events,Path(__file__))}))


if __name__=='__main__':
    run()
