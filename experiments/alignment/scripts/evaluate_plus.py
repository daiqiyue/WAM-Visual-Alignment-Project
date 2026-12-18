"""Official LIBERO-Plus Long development subset, isolated package and assets."""
import argparse
import json
import os
from pathlib import Path
import re
import sys
import time
import traceback

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'alignment'))
sys.path.insert(0,str(ROOT/'alignment/vendor/LIBERO-plus'))
from run_diagnostic import mp4
from wrappers.models import CurrentObservation
from simulator_logging import prepare_simulator_logging


def run(policy,spec,dest,record_video=True):
    # Import after selecting the isolated Plus package; never use the clean wrapper.
    from libero.libero.envs import OffScreenRenderEnv
    from robosuite.utils.transform_utils import quat2axisangle
    import libero.libero.envs.env_wrapper as wrapper
    assert 'alignment/vendor/LIBERO-plus' in str(Path(wrapper.__file__).resolve())
    source=ROOT/'alignment/vendor/LIBERO-plus/libero/libero'
    basefile=source/'bddl_files/libero_10'/(spec['name'].split('_view_')[0]+'.bddl')
    instruction=re.search(r'\(:language\s+(.*?)\)',basefile.read_text()).group(1)
    result={**spec,'success':None,'status':'running','package':wrapper.__file__,'steps':0,'exceptions':[]}
    env=None;frames=[];actions=[];start=time.perf_counter()
    np.random.seed(spec['policy_seed']);torch.manual_seed(spec['policy_seed']);torch.cuda.manual_seed_all(spec['policy_seed'])
    torch.cuda.reset_peak_memory_stats()
    try:
        # Official wrapper parses view/initstate/noise suffixes and strips them
        # before opening the base BDDL; light/background select distinct BDDLs.
        env=OffScreenRenderEnv(bddl_file_name=str(source/'bddl_files/libero_10'/(spec['name']+'.bddl')),camera_heights=256,camera_widths=256)
        env.seed(spec['policy_seed']);env.reset()
        initial=torch.load(source/'init_files/libero_10'/(spec['base_task_name']+'.pruned_init'),map_location='cpu',weights_only=False)
        obs=env.set_init_state(initial[spec.get('init_state_id',0)])
        for _ in range(10):obs,_,_,_=env.step([0,0,0,0,0,0,-1])
        # run_trial resets the parent policy before this renderer receives a proxy.
        for step in range(520):
            image=np.ascontiguousarray(obs['agentview_image'][::-1,::-1]);wrist=np.ascontiguousarray(obs['robot0_eye_in_hand_image'][::-1,::-1])
            frames.append(np.concatenate([image,wrist],axis=1))
            if step%8==0:
                state=np.concatenate([obs['robot0_eef_pos'],quat2axisangle(obs['robot0_eef_quat']),obs['robot0_gripper_qpos']]).astype(np.float32)
                chunk=policy.action(CurrentObservation(image,wrist,state,instruction),spec['policy_seed'])
            action=np.array(chunk[step%8],copy=True);action[6]=1 if action[6]<.5 else -1
            obs,_,done,_=env.step(action.tolist());actions.append(action);result['steps']=step+1
            success=bool(env.check_success())
            if done or success:
                result.update(success=success,termination_reason='simulator_success' if success else 'simulator_done');break
        else:result.update(success=False,termination_reason='520_step_limit')
        result['status']='completed'
    except Exception:
        result['status']='infrastructure_error';result['exceptions'].append(traceback.format_exc());raise
    finally:
        result['seconds']=time.perf_counter()-start;result['peak_allocated_bytes']=torch.cuda.max_memory_allocated()
        (dest/'metadata.json').write_text(json.dumps(result,indent=2)+'\n')
        np.save(dest/'actions.npy',np.asarray(actions))
        if frames and (record_video or result['success'] is False):mp4(dest/'simulator_rollout.mp4',frames,20)
        if env is not None:env.close()
    return result
