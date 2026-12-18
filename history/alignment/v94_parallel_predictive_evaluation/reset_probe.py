"""Four canonical clean resets on the actual allocation, no learned actions."""
import hashlib
import json
import os
import sys
from pathlib import Path
import numpy as np
import torch
from v33.common import ROOT,write,now


def ah(value):return hashlib.sha256(np.asarray(value).tobytes()).hexdigest()


def run(out,protocol):
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    from simulator_logging import prepare_simulator_logging
    prepare_simulator_logging(out/'logging')
    from bind_egl_cuda import bind_egl_to_current_cuda
    binding=bind_egl_to_current_cuda(out/'binding')
    sys.path.insert(0,str(ROOT/'phase1/vendor/LIBERO'))
    os.environ['LIBERO_CONFIG_PATH']=str(ROOT/'phase1/configs/libero')
    from libero.libero import benchmark,get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    from robosuite.utils.transform_utils import quat2axisangle
    suite=benchmark.get_benchmark_dict()['libero_10']();rows=[]
    for cid in ['clean_t00_i07','clean_t05_i07']:
        case=next(c for c in protocol['cases'] if c['case_id']==cid)
        task=next(suite.get_task(i) for i in range(suite.n_tasks) if suite.get_task(i).name==case['spec']['base_task_name'])
        expected=json.loads(Path(case['canonical_start_reference']).read_text())
        for repeat in range(2):
            np.random.seed(7);torch.manual_seed(7);torch.cuda.manual_seed_all(7)
            env=OffScreenRenderEnv(bddl_file_name=str(Path(get_libero_path('bddl_files'))/task.problem_folder/task.bddl_file),camera_heights=256,camera_widths=256)
            try:
                env.seed(7);env.reset()
                init=Path(get_libero_path('init_states'))/task.problem_folder/task.init_states_file
                raw=torch.load(init,map_location='cpu',weights_only=False)[case['spec']['init_state_id']]
                obs=env.set_init_state(raw)
                for _ in range(10):obs,_,_,_=env.step([0,0,0,0,0,0,-1])
                image=np.ascontiguousarray(obs['agentview_image'][::-1,::-1])
                wrist=np.ascontiguousarray(obs['robot0_eye_in_hand_image'][::-1,::-1])
                proprio=np.concatenate([obs['robot0_eef_pos'],quat2axisangle(obs['robot0_eef_quat']),obs['robot0_gripper_qpos']]).astype(np.float32)
                sim=env.sim.get_state().flatten()
                actual=dict(image_sha256=ah(image),wrist_sha256=ah(wrist),proprio_sha256=ah(proprio),
                    instruction=task.language,post_warmup_simulator_state_sha256=ah(sim))
                np.savez_compressed(out/f'{cid}_{repeat}.npz',image=image,wrist_image=wrist,proprio=proprio,simulator_state=sim)
                row=dict(case_id=cid,repeat=repeat,actual=actual,expected=expected,
                    fields_exact={k:actual[k]==v for k,v in expected.items()})
                row['passed']=all(row['fields_exact'].values());rows.append(row)
                write(out/'progress.json',dict(rows=rows,policy_actions=0))
                assert row['passed'],('Canonical renderer reset mismatch',row)
            finally:env.close()
    result=dict(status='completed_actual_allocation_zero_action_qualification',utc=now(),
        GPU_job=os.environ['SLURM_JOB_ID'],binding=binding,rows=rows,all_four_exact=True,
        policy_actions=0,new_rollouts=0,optimizer_updates=0)
    write(out/'completed.json',result)
    return result
