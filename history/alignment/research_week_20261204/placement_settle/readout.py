"""Check the existing grasp offset head on clean terminal transport images."""
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from v291_refresh_failure_physics.replay import VENDOR
from v33.evaluate import array_hash
from simulator_logging import prepare_simulator_logging
from research_week_20261204.scene_visual.validate import Trace
from research_week_20261204.grasp_offset_transfer.visual_fit import (
    Vision, load_calibration, score_parameters, setup,
)
from research_week_20261204.pre_release_geometry.control import load_events
from research_week_20261204.grasp_handoff.model import read, sha
from .bank import position

HERE=Path(__file__).resolve().parent
W=HERE.parent
ROOT=W.parents[1]


def run():
    job=setup()
    out=HERE/f'readout_{job["JobId"]}'
    out.mkdir()
    prepare_simulator_logging(out)
    from bind_egl_cuda import bind_egl_to_current_cuda
    bind_egl_to_current_cuda(out)
    sys.path.insert(0,str(VENDOR))
    os.environ['LIBERO_CONFIG_PATH']=str(ROOT/'phase1/configs/libero')
    from libero.libero.envs.env_wrapper import ControlEnv, OffScreenRenderEnv
    from robosuite.utils.transform_utils import quat2axisangle
    root=VENDOR/'libero/libero'

    def pose(obs):
        return np.r_[obs['robot0_eef_pos'],quat2axisangle(obs['robot0_eef_quat'].copy()),
                     obs['robot0_gripper_qpos']].astype(np.float32)

    old=W/'grasp_offset_transfer'
    checkpoint=old/'vision_train_7572978/models.json'
    assert sha(checkpoint)==read(checkpoint.parent/'trained.json')['sources'][str(checkpoint)]
    model=read(checkpoint)
    offset=old/'bank_7560799'
    data=read(offset/'verified.json')
    bank=HERE/'bank_7574216'
    center=bank/'medians.json'
    assert sha(center)==read(bank/'verified.json')['medians']
    placements=read(center)
    cal=load_calibration()
    network=Vision()
    plan=read(W/'grasp_aware_retrieval/direct_plan_7573692/plan.json')
    pred,labels,excluded=[],[],[]
    estimates=[]
    for item in plan['cases']:
        c=item['case']
        if c['category']!='Clean':
            continue
        case=c['case_id']
        b=Path(item['base'])
        old_result=read(b)
        donor=old_result['source']
        t=item['bank_task']
        phase_file=offset/f'task_{t}/records.json'
        assert sha(phase_file)==data['assets'][str(phase_file)]
        priors={v['end']:v for v in read(phase_file)['records'].get(str(donor),[])}
        events={}
        for g in load_events(t).get(str(donor),[]):
            k=g['release']-1
            role='/'.join(g['goal'])
            role_key=f'{t}/{g["subject"]}'
            if role_key not in model['groups'] or k not in priors or not placements[str(t)][role]['supported']:
                excluded.append(dict(case=case,goal=g['goal'],reason='unsupported readout or donor calibration'))
                continue
            tick=(k//8)*8
            events.setdefault(tick,[]).append((g,priors[k]['local'],role_key,placements[str(t)][role]['median_xyz']))
        if not events:
            continue

        name=c['spec']['base_task_name']
        bddl=root/'bddl_files/libero_10'/(name+'.bddl')
        init=root/'init_files/libero_10'/(name+'.pruned_init')
        initial=torch.load(init,map_location='cpu',weights_only=False)[c['spec']['init_state_id']]
        assert array_hash(np.asarray(initial,dtype=np.float64))==read(b.parent/'raw_initial_state_guard.json')['canonical_float64_sha256']
        assert sha(b.parent/'actions.npy')==old_result['actions'] and sha(b.parent/'initial_sim_state.npy')==old_result['initial']
        actions=np.load(b.parent/'actions.npy')
        if len(actions)<=max(events):
            excluded.append(dict(case=case,reason='source release not reached'))
        valid={k:v for k,v in events.items() if k<len(actions)}
        if not valid:
            continue
        env=ControlEnv(str(bddl),has_renderer=False,has_offscreen_renderer=False,use_camera_obs=False)
        try:
            env.seed(7)
            env.reset()
            env.set_init_state(initial)
            for _ in range(10):
                obs,_,_,_=env.step([0,0,0,0,0,0,-1])
            np.testing.assert_allclose(env.get_sim_state(),np.load(b.parent/'initial_sim_state.npy'),rtol=0,atol=1e-10)
            assert array_hash(pose(obs))==read(c['canonical_start_reference'])['proprio_sha256']
            sensor=Trace(env)
            case_states=[]
            for k in range(max(valid)+1):
                if k in valid:
                    sensor.record(env,None)
                    events=[]
                    for g,prior,group,target in valid[k]:
                        sub=position(env,g['subject'])
                        goal=position(env,g['target'])
                        truth=goal+target-sub
                        bit=sensor.samples[-1][1][sensor.names.index(sensor.subject_bodies[g['subject']])]
                        key=f'{case}/{k}/{g["subject"]}'
                        labels.append(dict(key=key,goal=g['goal'],truth=truth.tolist(),bilateral=bit==3))
                        events.append((key,int(g['role']),group,prior,np.asarray(target)))
                    case_states.append((k,pose(obs),env.get_sim_state().copy(),events))
                if k<max(valid):
                    obs,_,done,_=env.step(actions[k].tolist())
                    assert not done and not env.check_success()
        finally:
            env.close()

        render=OffScreenRenderEnv(bddl_file_name=str(bddl),camera_widths=128,camera_heights=128)
        try:
            render.seed(7);render.reset()
            for k,hand,state,events in case_states:
                obs=render.set_init_state(state)
                np.testing.assert_allclose(state,render.get_sim_state(),rtol=0,atol=1e-12)
                imgs=[np.ascontiguousarray(obs[col][::-1,::-1]) for col in ('agentview_image','robot0_eye_in_hand_image')]
                grid=network.grid(imgs)
                for key,role,group,prior,target in events:
                    values,seen=score_parameters(model,group,grid,hand,cal[t],prior)
                    receiver=np.asarray(old_result['scene_xyz'][role])
                    r=Rotation.from_rotvec(hand[3:6])
                    correction={a:(receiver+target-(hand[:3]+r.apply(x))).tolist() for a,x in values.items()}
                    pred.append(dict(case=case,key=key,step=k,estimate=correction,candidates_in_view=seen))
            print('checked pre-open images',case,len(case_states),flush=True)
        finally:
            render.close()
    file=out/'predictions.json'
    file.write_text(json.dumps(pred,indent=2)+'\n')
    truth={r['key']:r for r in labels}
    for row in read(file):
        y=np.asarray(truth[row['key']]['truth'])
        for a,v in row['estimate'].items():
            estimates.append(dict(case=row['case'],event=row['key'],arm=a,truth_correction_cm=(100*y).tolist(),
              estimated_correction_cm=(100*np.asarray(v)).tolist(),goal=truth[row['key']]['goal'],
              bilateral=truth[row['key']]['bilateral'],error_cm=float(100*np.linalg.norm(v-y)),
              positive_direction=bool(y@v>0)))
    summary={a:float(np.mean([x['error_cm'] for x in estimates if x['arm']==a and x['bilateral']]))
             for a in ('donor','prior','proprio','dino','shuffled')} if any(x['bilateral'] for x in estimates) else {}
    result=dict(job=job['JobId'],events=len(pred),excluded=excluded,held_events=sum(r['bilateral'] for r in labels),
        held_mean_error_cm=summary,records=estimates,predictions_sha256=sha(file),protocol=sha(HERE/'READOUT_PROTOCOL.md'))
    (out/'verified.json').write_text(json.dumps(result,indent=2)+'\n')
    print('clean release readouts',len(pred),summary,flush=True)


if __name__=='__main__':
    run()
