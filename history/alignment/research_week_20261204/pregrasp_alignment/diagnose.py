"""Decompose the first-grasp relative hand error on frozen action streams."""

import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from v291_refresh_failure_physics import replay
from v33.common import ROOT, sha, write
from v227_clean_metric_geometry.depth import read
from simulator_logging import prepare_simulator_logging
from research_week_20261204.scene_visual.validate import load
from research_week_20261204.scene_registered_demo.run import displacement
from .anchors import HERE, W, schedule


def run(task, out):
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    dest=out/f'task_{task}'
    dest.mkdir()
    prepare_simulator_logging(dest)
    os.environ['LIBERO_CONFIG_PATH']=str(ROOT/'phase1/configs/libero')
    sys.path.insert(0,str(replay.VENDOR))
    from libero.libero.envs.env_wrapper import ControlEnv
    from robosuite.utils.transform_utils import quat2axisangle

    registry=W/'grasp_aware_retrieval/direct_plan_7573692/plan.json'
    candidates=[i for i in read(registry)['cases'] if i['case']['task_index']==task]
    assert len(candidates)==4
    bank_task,={r['bank_task'] for r in candidates}
    split,lib=load(bank_task)
    source={x['e']:x for x in lib}
    timings=schedule(bank_task,lib,split['names'])
    vendor=replay.VENDOR/'libero/libero'
    rows=[]
    raw_step=ControlEnv.step
    for i in candidates:
        case=i['case']
        p=Path(i['base'])
        truth=read(p)
        for fn,key in [('actions.npy','actions'),('initial_sim_state.npy','initial'),('metadata.json','metadata')]:
            assert sha(p.parent/fn)==truth[key]
        donor=source[truth['source']]
        event=timings[donor['e']]
        target=event['subject']
        landmarks=np.asarray(truth['scene_xyz'])
        collected=[]

        def step(env,command):
            result=raw_step(env,command)
            o=result[0]
            stage=len(collected)-9
            wrist=np.r_[o['robot0_eef_pos'],quat2axisangle(o['robot0_eef_quat'].copy()),
                        o['robot0_gripper_qpos']].astype(np.float32)
            xyz=env.env.object_states_dict[target].get_geom_state()['pos'].copy() if stage>=0 else None
            collected.append((wrist,xyz))
            return result

        name=case['spec']['base_task_name']
        entry=dict(case=case,target=target,initial=str(vendor/'init_files/libero_10'/f'{name}.pruned_init'),
                   bddl=str(vendor/'bddl_files/libero_10'/f'{name}.bddl'))
        with TemporaryDirectory() as tmp, patch.object(ControlEnv,'step',step):
            tracefile=Path(tmp)/'trace.json'
            verify=replay.simulate(entry,dict(path=str(p.parent),score=bool(truth['success']),
                                   steps=truth['steps'],action_sha256=truth['actions']),tracefile)
            old=read(tracefile)
        assert len(collected)==truth['steps']+10 and verify['same_recorded_outcome']
        observed=collected[9:]
        ref=donor['pose'][:,:3]
        warp=displacement(ref,np.vstack([ref[0],donor['points']]),np.vstack([observed[0][0][:3],landmarks]))
        label=event['role']
        stored=landmarks[label]
        prior=donor['points'][label]
        points={}
        for key,k in {'reset':0,'trigger':event['onset'],'contact':event['contact']}.items():
            if k>=len(observed):
                continue
            wrist,center=observed[k]
            track=wrist[:3]-(ref[k]+warp[k])
            geometry=warp[k]-(stored-prior)
            perception=stored-center
            total=(wrist[:3]-center)-(ref[k]-prior)
            np.testing.assert_allclose(track+geometry+perception,total,atol=1e-12,rtol=0)
            points[key]=dict(frame=k,track_cm=(100*track).tolist(),geometry_cm=(100*geometry).tolist(),
                             perception_cm=(100*perception).tolist(),total_cm=(100*total).tolist(),
                             target_change_cm=(100*(center-observed[0][1])).tolist())
        rows.append(dict(case=case['case_id'],category=case['category'],source=truth['source'],
                         target=target,event=event,outcome=truth['success'],contact=verify['first_contact'],
                         sustained=verify['sustained_bilateral'],goal_steps={ '/'.join(g):v for g,v
                             in zip(old['goals'],verify['goal_steps'],strict=True)},
                         initial=truth['initial'],actions=truth['actions'],reference=str(p),points=points))
        print(case['case_id'],event['contact'],verify['sustained_bilateral'],flush=True)
    write(dest/'verified.json',dict(task=task,rows=rows,old_rollouts_replayed=len(rows),new_scores=0,
                                   plan_sha256=sha(registry),source_sha256=sha(__file__)))


if __name__=='__main__':
    run(int(sys.argv[1]),Path(sys.argv[2]))
