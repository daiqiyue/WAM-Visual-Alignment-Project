import csv
import json
import sys
import os
from pathlib import Path

import numpy as np
import torch
from research_week_20261204.next_hand_supervision.run import read, digest, save_csv
from v33.evaluate import array_hash
from v243_target_approach import replay
from v149_background_contact_replay.replay import Trace
from simulator_logging import prepare_simulator_logging

HERE=Path(__file__).resolve().parent
W=HERE.parent
ALIGN=W.parent
DIRECT=W/'motion_direct'

def trajectory(env,folder,ref,spec,target,offset,trigger,arm,case,task,category,assets):
    from robosuite.utils.transform_utils import quat2axisangle
    meta=read(folder/'metadata.json')
    cmd=np.load(folder/'actions.npy')
    assert digest(folder/'metadata.json')==ref['metadata_sha256'] and digest(folder/'actions.npy')==ref['actions_sha256']
    raw=torch.load(assets/'init_files/libero_10'/(spec['base_task_name']+'.pruned_init'),map_location='cpu',weights_only=False)[spec['init_state_id']]
    assert array_hash(np.asarray(raw,dtype=np.float64))==read(folder/'raw_initial_state_guard.json')['canonical_float64_sha256'],'raw'
    env.seed(7);env.reset();env.set_init_state(raw)
    for _ in range(10):obs,_,_,_=env.step([0,0,0,0,0,0,-1])
    np.testing.assert_allclose(env.sim.get_state().flatten(),np.load(folder/'initial_sim_state.npy'),atol=1e-10,rtol=0)
    state=np.r_[obs['robot0_eef_pos'],quat2axisangle(obs['robot0_eef_quat'].copy()),obs['robot0_gripper_qpos']].astype(np.float32)
    assert array_hash(state)==ref['proprio'],'first proprio'
    trace=Trace(env);surface=replay.Target(env,trace,target)
    idx=trace.bodies[trace.names.index(target)]
    initial=env.sim.data.body_xpos[idx].copy();rows=[];at=None
    assert len(cmd)==meta['steps']
    for step,a in enumerate(cmd,1):
        obs,_,done,_=env.step(a.tolist());success=bool(env.check_success())
        if step==trigger:at=env.sim.get_state().flatten().copy()
        if step-trigger in (0,4,8,16):
            pos=env.sim.data.body_xpos[idx].copy();lower,upper=surface.distance(env.sim.data)[2:]
            rows.append(dict(case=case,arm=arm,category=category,task=task,at=step-trigger,step=step,
                goal_cm=100*np.linalg.norm(pos+offset-obs['robot0_eef_pos']),both_pad_lower_cm=100*lower,
                both_pad_upper_cm=100*upper,object_move_cm=100*np.linalg.norm(pos-initial),steps=len(cmd),success=int(meta['success'])))
        if step<len(cmd):assert not (done or success),'early termination'
    assert success==bool(meta['success']) and at is not None,'terminal success'
    if 'step_limit' in meta['termination_reason']:assert not done
    else:assert done or success
    return at,rows

def run(task,root):
    out=root/f'task_{task:02d}';out.mkdir()
    os.environ['LIBERO_CONFIG_PATH']=str(ALIGN.parent/'phase1/configs/libero')
    sys.path.insert(0,str(replay.VENDOR));prepare_simulator_logging(out)
    from libero.libero.envs.env_wrapper import ControlEnv
    result=DIRECT/'result'
    assert digest(result/'cases.csv')==read(result/'completed.json')['sources']['cases.csv']
    with (result/'cases.csv').open() as f:part=[r for r in csv.DictReader(f) if int(r['task'])==task]
    assert len(part)==12
    historic={r['case_id']:r for r in read(ALIGN/'v184_query_free_wrist_policy/development/summary.json')['rows'] if r['arm']=='query_free_wrist_alignment'}
    specs={c['case_id']:c['spec'] for c in read(DIRECT/'lock.json')['cases']}
    head=read(DIRECT/'clean_motion_weights.json')
    samples=read(ALIGN/'v320_contact_lead_visual_probe/plan.json')['tasks']
    assets=replay.VENDOR/'libero/libero'
    rows=[];checks=[];missing=[]
    for case in sorted({r['case'] for r in part}):
        base=historic[case];origin=Path(base['metadata']).parent
        first=read(origin/'first_input.json')
        t=head['instruction_map'][first['instruction']];trigger=head['tasks'][str(t)]['trigger']
        target,={s['target'] for s in samples[str(t)]['samples'] if s['split']=='train'}
        labels=W/'contact_pose_reference'/f'CPU_7550588_t{t}'
        assert digest(labels/'labels.json')==read(labels/'completed.json')['labels']
        offset=np.mean([np.array(s['hand_at_contact'])-s['object_now'] for s in read(labels/'labels.json') if s['split']=='train'],axis=0)
        group={'native':origin}
        group.update({r['arm']:Path(r['metadata']).parent for r in part if r['case']==case})
        spec=specs[case];states=[];pending=[]
        for arm,folder in group.items():
            proof=dict(actions_sha256=base['executed_action_array_sha256'],metadata_sha256=base['metadata_sha256']) if arm=='native' else read(folder/'verified.json')
            proof['proprio']=first['proprio_sha256']
            env=ControlEnv(str(assets/'bddl_files/libero_10'/(spec['base_task_name']+'.bddl')),has_renderer=False,has_offscreen_renderer=False,use_camera_obs=False)
            try:
                state,rr=trajectory(env,folder,proof,spec,target,offset,trigger,arm,case,task,base['category'],assets)
                if states:np.testing.assert_array_equal(state,states[0])
                states.append(state);pending.extend(rr);checks.append((case,arm))
            except (AssertionError,ValueError) as exc:missing.append(dict(case=case,arm=arm,error=repr(exc)))
            finally:env.close()
        if len(states)==4:rows.extend(pending)
    if rows:save_csv(out/'cases.csv',rows)
    (out/'completed.json').write_text(json.dumps(dict(checked=checks,missing=missing,expected=16,cases_sha256=digest(out/'cases.csv') if rows else None),indent=2))
if __name__=='__main__':run(int(sys.argv[1]),Path(sys.argv[2]))
