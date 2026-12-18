"""Reconstruct ten existing canonical starts. Execute no policy actions or rollouts."""
import os
import sys
import json
import hashlib
from pathlib import Path
import numpy as np
import torch
from .prepare import ROOT, BASE, SHARED, ASSETS, write


def ah(value):
    return hashlib.sha256(np.asarray(value).tobytes()).hexdigest()


def main():
    from simulator_logging import prepare_simulator_logging
    prepare_simulator_logging(BASE/'capture_logging')
    from bind_egl_cuda import bind_egl_to_current_cuda
    bind_egl_to_current_cuda(BASE/'capture_binding')
    sys.path.insert(0,str(ROOT/'phase1/vendor/LIBERO'))
    os.environ['LIBERO_CONFIG_PATH']=str(ROOT/'phase1/configs/libero')
    from libero.libero import benchmark,get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    from robosuite.utils.transform_utils import quat2axisangle
    plan=json.loads((BASE/'diagnostic_plan.json').read_text())
    suite=benchmark.get_benchmark_dict()['libero_10']()
    records=[]
    for case in plan['initial_capture_cases']:
        cid=case['case_id']; spec=case['spec'];task=suite.get_task(case['task_index'])
        assert task.name==spec['base_task_name']
        np.random.seed(7);torch.manual_seed(7);torch.cuda.manual_seed_all(7)
        env=OffScreenRenderEnv(bddl_file_name=str(Path(get_libero_path('bddl_files'))/task.problem_folder/task.bddl_file),camera_heights=256,camera_widths=256)
        try:
            env.seed(7);env.reset()
            init=Path(get_libero_path('init_states'))/task.problem_folder/task.init_states_file
            states=torch.load(init,map_location='cpu',weights_only=False)
            obs=env.set_init_state(states[spec['init_state_id']])
            for _ in range(10):obs,_,_,_=env.step([0,0,0,0,0,0,-1])
            image=np.ascontiguousarray(obs['agentview_image'][::-1,::-1])
            wrist=np.ascontiguousarray(obs['robot0_eye_in_hand_image'][::-1,::-1])
            proprio=np.concatenate([obs['robot0_eef_pos'],quat2axisangle(obs['robot0_eef_quat']),obs['robot0_gripper_qpos']]).astype(np.float32)
            state=env.sim.get_state().flatten()
            actual=dict(image_sha256=ah(image),wrist_sha256=ah(wrist),proprio_sha256=ah(proprio),instruction=task.language,post_warmup_simulator_state_sha256=ah(state))
            expected=json.loads((SHARED/'assets/cosmos_visual_alignment/v34_action_sensitive_alignment/canonical_starts'/f'{cid}.json').read_text())
            match=actual==expected
            record=dict(case_id=cid,passed=match,actual=actual,expected=expected,policy_actions=0)
            records.append(record)
            if match:
                dest=ASSETS/'initial_observations'/f'{cid}.npz';dest.parent.mkdir(parents=True,exist_ok=True)
                np.savez_compressed(dest,image=image,wrist_image=wrist,proprio=proprio,instruction=np.array(task.language))
            write(BASE/'capture_completed.json',dict(status='running',cases=records,new_policy_actions=0,new_rollouts=0))
            print('canonical_capture',cid,match,flush=True)
        finally:env.close()
    assert all(r['passed'] for r in records)
    write(BASE/'capture_completed.json',dict(status='completed',cases=records,new_policy_actions=0,new_rollouts=0))


if __name__=='__main__':main()
