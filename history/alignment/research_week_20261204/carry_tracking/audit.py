"""Measure actual contact loss and causal tracking lag from frozen action streams."""
import csv
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from v291_refresh_failure_physics import replay
from simulator_logging import prepare_simulator_logging
from research_week_20261204.scene_registered_demo.run import displacement
from research_week_20261204.scene_visual.validate import load
from .schedule import HERE, phases, projected_lag, read, sha

W=HERE.parent
ROOT=W.parents[1]


def phases_observed(table, reference, poses, trace, actions):
    events = []
    for window in table:
        c,r = window['contact'],window['release']
        idx=trace['subjects'].index(trace['subject_bodies'][window['target']])
        early=max(0,c-8)
        end=min(len(actions),r)
        if end<=early+2:
            continue
        values=trace['samples']
        steps=np.arange(early,end+1)
        bilateral=np.array([values[k][1][idx]==3 and k>0 and actions[k-1,6]>0 for k in steps])
        xyz=np.array([values[k][2][idx] for k in steps])
        candidates=np.flatnonzero(np.convolve(bilateral.astype(int),np.ones(3,int),'valid')==3)
        acquired=int(candidates[0]+early) if len(candidates) else None
        last=int(steps[bilateral][-1]) if acquired is not None else None
        moved=bool(acquired is not None and np.linalg.norm(xyz-xyz[0],axis=1).max()>.02)
        complete=end==r
        lost=int(last+1) if moved and complete and r-last-1>=4 else None
        down_cm=float(100*(xyz[last-early,2]-xyz[-1,2])) if lost is not None else None
        checks=[]
        for k in range(8,end,8):
            if c+8>k or k>r-8:
                continue
            lag,limit=projected_lag(reference,poses[k],k)
            widths=np.abs(poses[k-8:k+1,6]-poses[k-8:k+1,7])
            checks.append(dict(step=k,lag_cm=100*lag,limit_cm=100*limit,alarm=bool(lag>=limit),
                opening_cm=float(100*widths[-1]),opening_change_cm=float(100*(widths[-1]-widths[0])),
                stable_before=bool(moved and acquired+2<=k and (lost is None or lost>k)),
                onset_next_chunk=bool(lost is not None and k<lost<=k+8)))
        events.append(dict(**window,acquired=acquired,moved=moved,observed_release=complete,last_bilateral=last,
                           sustained_loss=lost,down_cm=down_cm,checks=checks))
    return events


def run(task,out):
    dest=out/f'task_{task}'
    dest.mkdir()
    prepare_simulator_logging(dest)
    registry=W/'grasp_aware_retrieval/direct_plan_7573692/plan.json'
    plan=read(registry)
    available=W/'grasp_aware_retrieval/direct_results'
    receipt=read(available/'verified.json')
    assert receipt['plan']==sha(registry) and receipt['paired_cases']==sha(available/'paired_cases.csv')
    with (available/'paired_cases.csv').open() as f:
        comparison={r['case']:r for r in csv.DictReader(f)}
    with (W/'initial_visual_grasp/results/paired_stages.csv').open() as f:
        targets={r['case']:r['target'] for r in csv.DictReader(f) if r['arm']=='dino'}
    portfolios = {}
    sys.path.insert(0,str(replay.VENDOR))
    os.environ['LIBERO_CONFIG_PATH']=str(ROOT/'phase1/configs/libero')
    from libero.libero.envs.env_wrapper import ControlEnv
    from robosuite.utils.transform_utils import quat2axisangle
    raw_step=ControlEnv.step
    root=replay.VENDOR/'libero/libero'
    results=[]
    for i in plan['cases']:
        c=i['case']
        if c['task_index']!=task:
            continue
        cid=c['case_id']
        t=i['bank_task']
        if t not in portfolios:
            _, library=load(t)
            portfolios[t]=({r['e']:r for r in library},phases(t,library))
        library,events=portfolios[t]
        base_path=Path(i['base'])
        original=read(base_path)
        sources = [('base',base_path,original['source']),
                   ('relation',Path(comparison[cid]['relation_proof']),i['choices']['relation'])]
        name=c['spec']['base_task_name']
        entry=dict(case=c,target=targets[cid],initial=str(root/'init_files/libero_10'/(name+'.pruned_init')),
                   bddl=str(root/'bddl_files/libero_10'/(name+'.bddl')))
        cache={}
        for arm,p,donor in sources:
            v=read(p)
            assert (v.get('source',v.get('donor'))==donor and v['initial']==original['initial'])
            for n,k in [('metadata.json','metadata'),('actions.npy','actions'),('initial_sim_state.npy','initial')]:
                assert sha(p.parent/n)==v[k]
            key=(donor,v['actions'])
            if key not in cache:
                observations=[]
                def step(env,cmd):
                    out=raw_step(env,cmd)
                    s=out[0]
                    observations.append(np.r_[s['robot0_eef_pos'],quat2axisangle(s['robot0_eef_quat'].copy()),
                                              s['robot0_gripper_qpos']].astype(np.float32))
                    return out
                with TemporaryDirectory() as tmp,patch.object(ControlEnv,'step',step):
                    tfile=Path(tmp)/'trace.json'
                    record=dict(path=str(p.parent),score=bool(v['success']),steps=v['steps'],action_sha256=v['actions'])
                    physical=replay.simulate(entry,record,tfile)
                    tr=read(tfile)
                assert len(observations)==v['steps']+10 and physical['same_recorded_outcome']
                poses=np.stack(observations[-(v['steps']+1):]).astype(float)
                b=library[donor]
                points=np.asarray(original['scene_xyz'])
                reference=b['pose'][:,:3]+displacement(b['pose'][:,:3],np.vstack([b['pose'][0,:3],b['points']]),
                                            np.vstack([poses[0,:3],points]))
                actions=np.load(p.parent/'actions.npy')
                observed=phases_observed(events[donor],reference,poses,tr,actions)
                cache[key]=dict(events=observed,steps=v['steps'],success=v['success'],actions=v['actions'],
                                goals=[g for g,z in zip(tr['goals'],tr['samples'][-1][-1]) if not z])
            results.append(dict(case=cid,category=c['category'],arm=arm,donor=donor,**cache[key]))
    assert len(results)==8
    (dest/'trials.json').write_text(json.dumps(results)+'\n')
    print('verified matched carry replays',task,len(results),flush=True)


if __name__=='__main__':
    run(int(sys.argv[1]),Path(sys.argv[2]))
