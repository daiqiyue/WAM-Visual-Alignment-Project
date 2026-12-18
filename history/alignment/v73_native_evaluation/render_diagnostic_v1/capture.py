"""Minimal zero-policy reproduction: preserve actual vectors, no model loaded."""
import os,sys,json,hashlib,platform
from pathlib import Path
import numpy as np
import torch
from v33.common import ROOT,SHARED,write,now,sha,allocation

BASE=Path(__file__).resolve().parent
ASSETS=SHARED/'assets/cosmos_visual_alignment/v73_native_evaluation/render_diagnostic_v1'
def ah(x):return hashlib.sha256(np.asarray(x).tobytes()).hexdigest()

def main():
    allocation();torch.set_num_threads(8);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    p=json.loads((BASE/'execution_plan.json').read_text())
    for f,h in p['sources'].items():assert sha(ROOT/f)==h,f
    from v34 import safe_storage
    safe_storage.BASE=BASE;safe_storage.storage_check(100_000_000)
    from simulator_logging import prepare_simulator_logging
    prepare_simulator_logging(BASE/'logging')
    from bind_egl_cuda import bind_egl_to_current_cuda
    bind_egl_to_current_cuda(BASE/'binding')
    sys.path.insert(0,str(ROOT/'phase1/vendor/LIBERO'));os.environ['LIBERO_CONFIG_PATH']=str(ROOT/'phase1/configs/libero')
    from libero.libero import benchmark,get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    from robosuite.utils.transform_utils import quat2axisangle
    suite=benchmark.get_benchmark_dict()['libero_10']();ASSETS.mkdir(parents=True,exist_ok=True);rows=[]
    for case in p['cases']:
        cid=case['case_id'];spec=case['spec'];task=suite.get_task(case['task_index']);assert task.name==spec['base_task_name']
        np.random.seed(7);torch.manual_seed(7);torch.cuda.manual_seed_all(7)
        env=OffScreenRenderEnv(bddl_file_name=str(Path(get_libero_path('bddl_files'))/task.problem_folder/task.bddl_file),camera_heights=256,camera_widths=256)
        try:
            env.seed(7);env.reset();init=Path(get_libero_path('init_states'))/task.problem_folder/task.init_states_file
            states=torch.load(init,map_location='cpu',weights_only=False);obs=env.set_init_state(states[spec['init_state_id']])
            for _ in range(10):obs,_,_,_=env.step([0,0,0,0,0,0,-1])
            before=env.sim.get_state().flatten().copy()
            image=np.ascontiguousarray(obs['agentview_image'][::-1,::-1]);wrist=np.ascontiguousarray(obs['robot0_eye_in_hand_image'][::-1,::-1])
            proprio=np.concatenate([obs['robot0_eef_pos'],quat2axisangle(obs['robot0_eef_quat']),obs['robot0_gripper_qpos']]).astype(np.float32)
            after=env.sim.get_state().flatten().copy();reference=np.load(case['reference_vector'],allow_pickle=False)
            assert before.shape==after.shape==reference.shape
            dest=ASSETS/cid;dest.mkdir();np.save(dest/'actual_before_observation.npy',before);np.save(dest/'actual_after_observation.npy',after)
            difference=after-reference;nq,nv,na=int(env.sim.model.nq),int(env.sim.model.nv),int(env.sim.model.na)
            expected=json.loads(Path(case['canonical_start_reference']).read_text())
            actual=dict(image_sha256=ah(image),wrist_sha256=ah(wrist),proprio_sha256=ah(proprio),instruction=task.language,post_warmup_simulator_state_sha256=ah(after))
            changed=np.flatnonzero(difference!=0)
            row=dict(case_id=cid,before_after_observation_exact=np.array_equal(before,after),
                actual=actual,expected=expected,all_fields_exact=actual==expected,
                dtype=str(after.dtype),shape=list(after.shape),nq=nq,nv=nv,na=na,
                actual_time=float(after[0]),reference_time=float(reference[0]),
                max_abs=float(np.abs(difference).max()),changed_indices=changed.tolist(),
                differing_values=[dict(index=int(i),actual=float(after[i]),reference=float(reference[i]),delta=float(difference[i])) for i in changed],
                actual_vectors=str(dest),reference_vector=case['reference_vector'],policy_actions=0)
            rows.append(row);write(BASE/'progress.json',dict(status='running',cases=rows,new_rollouts=0,new_training_updates=0));print(cid,'max_abs',row['max_abs'],'changed',len(changed),flush=True)
        finally:env.close()
    cpu=[s.strip() for s in Path('/proc/cpuinfo').read_text().splitlines() if s.startswith('model name')][:1]
    write(BASE/'completed.json',dict(status='completed',utc=now(),GPU_job=os.environ['SLURM_JOB_ID'],cases=rows,
        CPU_model=cpu,CUDA_name=torch.cuda.get_device_name(),python=platform.python_version(),
        imported_libero=sys.modules['libero'].__file__,new_rollouts=0,new_training_updates=0,
        scope='diagnostic only; preserve strict equality result, no tolerance-based admission'))
if __name__=='__main__':main()
