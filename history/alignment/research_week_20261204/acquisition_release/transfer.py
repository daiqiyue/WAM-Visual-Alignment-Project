"""Verify acquisition and detector declarations on each frozen or switched controller."""
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

from .replay import event
from .detector import HERE,W,rows,sha,dump_rows,features,probability,summary
from research_week_20261204.causal_approach.gate import OnlineGate,read
from v243_target_approach import replay as physics
from v149_background_contact_replay.replay import Trace,touching
from simulator_logging import prepare_simulator_logging
from v33.evaluate import array_hash

def run(task,stage,out):
    dest=out/f'task_{task}';dest.mkdir()
    sys.path.insert(0,str(physics.VENDOR))
    os.environ['LIBERO_CONFIG_PATH']=str(W.parent.parent/'phase1/configs/libero')
    prepare_simulator_logging(dest)
    from robosuite.utils.transform_utils import quat2axisangle
    from libero.libero.envs.env_wrapper import ControlEnv
    sources={'donor':(W.parent/'v119_wrist_change/paired_eval/20000/summary.json','change_weighted_wrist'),
             'native':(W.parent/'v184_query_free_wrist_policy/development/summary.json','query_free_wrist_alignment')}
    old={arm:{r['case_id']:r for r in read(f)['rows'] if r['arm']==name} for arm,(f,name) in sources.items()}
    cases=[r for r in read(W/'motion_direct/lock.json')['cases'] if r['task_index']==task]
    instructions=read(W/'motion_direct/clean_motion_weights.json')['instruction_map']
    targets=read(W.parent/'v320_contact_lead_visual_probe/plan.json')['tasks']
    gates=read(W/'causal_approach/stage_7551412/parameters.json')
    detector=read(HERE/'detector.json')
    assert sha(HERE/'detector.json')==read(HERE/'clean_verified.json')['detector']
    assets=physics.VENDOR/'libero/libero';rr=[]
    for c in cases:
        cid=c['case_id'];spec=c['spec']
        start=read(Path(old['native'][cid]['metadata']).parent/'first_input.json')
        task_id=instructions[start['instruction']]
        target_name,={s['target'] for s in targets[str(task_id)]['samples'] if s['split']=='train'}
        arms={'old':('donor','native'),'new':('observed','fixed24','until_end'),'overdue':('overdue',)}[stage]
        for arm in arms:
            online=None
            if arm in old:
                ref=old[arm][cid];folder=Path(ref['metadata']).parent
                assert sha(folder/'actions.npy')==ref['executed_action_array_sha256'] and sha(folder/'metadata.json')==ref['metadata_sha256']
            else:
                f,=((W/'overdue_acquisition').glob(f'direct_*/observed/{cid}/verified.json') if arm=='overdue'
                    else HERE.glob(f'direct_*/{arm}/{cid}/verified.json'))
                ref=read(f);folder=f.parent
                assert sha(folder/'actions.npy')==ref['actions'] and sha(folder/'metadata.json')==ref['metadata']
                online=read(folder/'decisions.json');assert sha(folder/'decisions.json')==ref['decisions']
            cmds=np.load(folder/'actions.npy')
            raw=torch.load(assets/'init_files/libero_10'/(spec['base_task_name']+'.pruned_init'),map_location='cpu',weights_only=False)[spec['init_state_id']]
            assert array_hash(np.asarray(raw,dtype=np.float64))==read(folder/'raw_initial_state_guard.json')['canonical_float64_sha256']
            env=ControlEnv(str(assets/'bddl_files/libero_10'/(spec['base_task_name']+'.bddl')),has_renderer=False,has_offscreen_renderer=False,use_camera_obs=False)
            try:
                env.seed(7);env.reset();env.set_init_state(raw)
                for _ in range(10):obs,_,_,_=env.step([0,0,0,0,0,0,-1])
                np.testing.assert_allclose(env.sim.get_state().flatten(),np.load(folder/'initial_sim_state.npy'),atol=1e-10,rtol=0)
                trace=Trace(env);ix=trace.names.index(target_name)
                positions=[];codes=[];poses=[];onset=OnlineGate(gates[str(task_id)]);declared=None
                for step in range(len(cmds)+1):
                    d=env.sim.data
                    pair=[(d.contact[i].geom1,d.contact[i].geom2) for i in range(d.ncon)]
                    codes.append(touching(pair,*trace.finger_geoms,[trace.targets[ix]])[0])
                    positions.append(d.body_xpos[trace.bodies[ix]].copy())
                    if step==len(cmds):break
                    if step%8==0:
                        pose=np.r_[obs['robot0_eef_pos'],quat2axisangle(obs['robot0_eef_quat'].copy()),obs['robot0_gripper_qpos']].astype(np.float32)
                        if step==0:assert array_hash(pose)==start['proprio_sha256']
                        poses.append(pose);onset.advance(pose)
                        score=probability(detector,features(poses))
                        if onset.trigger is not None and declared is None and score>=detector['settings']['observed']:declared=step
                        if online is not None:
                            v=online[step//8]
                            if arm=='overdue':
                                assert (score,onset.trigger,declared is not None)==(v['score'],v['original_onset'],v['acquired'])
                            else:
                                assert (score,onset.trigger,declared)==(v['score'],v['onset'],v['declared'])
                    obs,_,done,_=env.step(cmds[step].tolist())
                    success=bool(env.check_success())
                    if step+1<len(cmds):assert not (done or success)
                assert int(success)==int(ref['success']) and (done or success or len(cmds)==520)
                b,t=event(codes,positions)
                rr.append(dict(case=cid,task=task,category=c['category'],arm=arm,target=target_name,steps=len(cmds),success=int(success),
                    onset=onset.trigger,declared=declared,contact=b,confirmed=t,sha256=sha(folder/'actions.npy')))
            finally:env.close()
    assert len(rr)=={'old':8,'new':12,'overdue':4}[stage]
    dump_rows(dest/'rows.csv',rr)

def report(stage,out):
    rr=[r for task in range(10) for r in rows(out/f'task_{task}/rows.csv')]
    assert len(rr)==len({(r['arm'],r['case']) for r in rr})=={'old':80,'new':120,'overdue':40}[stage]
    outmetrics={}
    for a in sorted(set(r['arm'] for r in rr)):
        info={}
        for cat in ('Clean','Background Textures','Light Conditions','Sensor Noise','OOD'):
            part=[r for r in rr if r['arm']==a and (r['category']!='Clean' if cat=='OOD' else r['category']==cat)]
            conv=lambda v:int(v) if v else None
            m=summary([(conv(r['declared']),conv(r['confirmed'])) for r in part])
            info[cat]=dict(**m,success=sum(int(r['success']) for r in part),acquired=sum(bool(r['confirmed']) for r in part),
                           failed_after_acquisition=sum(bool(r['confirmed']) and r['success']=='0' for r in part),
                           succeeded_without_acquisition=sum(not r['confirmed'] and r['success']=='1' for r in part))
        outmetrics[a]=info
    dump_rows(out/'cases.csv',rr)
    (out/'physical.json').write_text(json.dumps(dict(metrics=outmetrics,cases=sha(out/'cases.csv'),stage=stage,detector=sha(HERE/'detector.json')),indent=2))
    print({k:v['OOD'] for k,v in outmetrics.items()})
if __name__=='__main__':
    if sys.argv[1]=='report':report(sys.argv[2],Path(sys.argv[3]))
    else:run(int(sys.argv[1]),sys.argv[2],Path(sys.argv[3]))
