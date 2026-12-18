"""Validate the clean temporal gate against physical contact on archived native trajectories."""
import csv
import json
import os
import sys
from pathlib import Path
import numpy as np
from research_week_20261204.causal_approach.gate import HERE,OnlineGate,read,sha,save_csv
from research_week_20261204.motion_direct_physics.measure import trajectory
from v243_target_approach import replay as physics
from v149_background_contact_replay.replay import Trace,touching
from simulator_logging import prepare_simulator_logging

W=HERE.parent
ALIGN=W.parent

def first_grasp(contacts,positions):
    bilateral=np.asarray(contacts)==3;xyz=np.array(positions)
    for i in np.flatnonzero(bilateral & ~np.r_[False,bilateral[:-1]]):
        if i+3<=len(bilateral) and bilateral[i:i+3].all() and np.linalg.norm(xyz[i:i+25]-xyz[i],axis=1).max()>=.02:
            return int(i)
    return None

def run(dataset_job,task,out):
    out=out/f'task_{task:02d}';out.mkdir()
    os.environ['LIBERO_CONFIG_PATH']=str(ALIGN.parent/'phase1/configs/libero')
    sys.path.insert(0,str(physics.VENDOR));prepare_simulator_logging(out)
    from libero.libero.envs.env_wrapper import ControlEnv
    from robosuite.utils.transform_utils import quat2axisangle
    stage=HERE/('stage_'+dataset_job)
    assert sha(stage/'parameters.json')==read(stage/'completed.json')['parameters_sha256']
    params=read(stage/'parameters.json')
    hist={r['case_id']:r for r in read(ALIGN/'v184_query_free_wrist_policy/development/summary.json')['rows'] if r['arm']=='query_free_wrist_alignment'}
    original=W/'motion_direct'
    cohort=[c for c in read(original/'lock.json')['cases'] if c['task_index']==task]
    assert len(cohort)==4
    motion=read(original/'clean_motion_weights.json')
    clean=read(ALIGN/'v320_contact_lead_visual_probe/plan.json')['tasks']
    prev=W/'motion_direct_physics/CPU_7551256'/f'task_{task:02d}'
    assert sha(prev/'cases.csv')==read(prev/'completed.json')['cases_sha256']
    with (prev/'cases.csv').open() as f:rr={(r['case'],int(r['step'])):r for r in csv.DictReader(f) if r['arm']=='native'}
    rows=[];series=[]
    for c in cohort:
        cid=c['case_id'];r=hist[cid];folder=Path(r['metadata']).parent
        start=read(folder/'first_input.json');t=motion['instruction_map'][start['instruction']]
        surface_name,={s['target'] for s in clean[str(t)]['samples'] if s['split']=='train'}
        clock=params[str(t)]['clock'];gate=OnlineGate(params[str(t)])
        l=W/'contact_pose_reference'/f'CPU_7550588_t{t}'/'labels.json'
        offset=np.mean([np.asarray(s['hand_at_contact'])-s['object_now'] for s in read(l) if s['split']=='train'],axis=0)
        assets=physics.VENDOR/'libero/libero'
        spec=c['spec']
        env=ControlEnv(str(assets/'bddl_files/libero_10'/(spec['base_task_name']+'.bddl')),has_renderer=False,has_offscreen_renderer=False,use_camera_obs=False)
        original_step=env.step; contacts=[];positions=[];sampled={};count=-10;trace=None
        def step(action):
            nonlocal count,trace
            ans=original_step(action);count+=1
            if count<0:return ans
            if trace is None:
                trace=Trace(env)
            ix=trace.names.index(surface_name);data=env.sim.data
            pairs=[(data.contact[j].geom1,data.contact[j].geom2) for j in range(data.ncon)]
            code=touching(pairs,*trace.finger_geoms,[trace.targets[ix]])[0]
            contacts.append(code);positions.append(data.body_xpos[trace.bodies[ix]].copy())
            if count%8==0 and count<int(r['steps']):
                obs=ans[0];pose=np.r_[obs['robot0_eef_pos'],quat2axisangle(obs['robot0_eef_quat'].copy()),obs['robot0_gripper_qpos']].astype(np.float32)
                p,active=gate.advance(pose)
                surface=physics.Target(env,trace,surface_name) if count==0 else sampled['surface']
                sampled['surface']=surface
                lower,upper=surface.distance(data)[2:]
                sampled[count]=(100*lower,100*upper)
                series.append(dict(case=cid,step=count,probability=p,observed_active=active,clock_active=count-clock in (0,8,16),
                                   pad_lower_cm=100*lower,pad_upper_cm=100*upper,contact_code=code))
            return ans
        env.step=step
        try:
            proof=dict(actions_sha256=r['executed_action_array_sha256'],metadata_sha256=r['metadata_sha256'],proprio=start['proprio_sha256'])
            _,check=trajectory(env,folder,proof,spec,surface_name,offset,motion['tasks'][str(t)]['trigger'],'native',cid,task,c['category'],assets)
            for q in check:
                np.testing.assert_allclose([q['goal_cm'],q['both_pad_upper_cm']],[float(rr[cid,q['step']][k]) for k in ('goal_cm','both_pad_upper_cm')],atol=1e-7,rtol=0)
        finally:env.close()
        assert len(contacts)==int(r['steps'])+1
        contact=first_grasp(contacts,positions)
        for method,trig in [('clock',clock),('observed',gate.trigger)]:
            selected=[] if trig is None else [q for q in (trig,trig+8,trig+16) if q+4<=int(r['steps'])]
            rows.append(dict(case=cid,task=task,category=c['category'],success=int(r['success']),contact=contact,method=method,trigger=trig,
                windows=len(selected),hits=None if contact is None else sum(contact-24<=q<contact for q in selected),
                pad_lower_cm=None if not selected else sampled[selected[0]][0],pad_upper_cm=None if not selected else sampled[selected[0]][1]))
    save_csv(out/'scores.csv',rows);save_csv(out/'sequence.csv',series)
    (out/'completed.json').write_text(json.dumps(dict(cases=4,physics_verified=True,scores=sha(out/'scores.csv'),sequence=sha(out/'sequence.csv')),indent=2))
if __name__=='__main__':run('7551412',int(sys.argv[1]),Path(sys.argv[2]))
