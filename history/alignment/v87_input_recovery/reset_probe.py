"""Two resets per blocked clean case, no learned policy or policy actions."""
import os,sys,json,hashlib,inspect
from pathlib import Path
import numpy as np
import torch
from v33.common import ROOT,SHARED,allocation,write,sha,digest,now

BASE=ROOT/'alignment/v87_input_recovery'
ASSETS=SHARED/'assets/cosmos_visual_alignment/v87_input_recovery'
def ah(x):return hashlib.sha256(np.asarray(x).tobytes()).hexdigest()


def main():
    allocation();torch.set_num_threads(8)
    p=json.loads((BASE/'probe_plan.json').read_text());assert p['identity_sha256']==digest({k:v for k,v in p.items() if k!='identity_sha256'})
    for f,h in p['sources'].items():assert sha(ROOT/f)==h,f
    from v34 import safe_storage
    safe_storage.BASE=BASE;capacity=safe_storage.storage_check(10_000_000)
    out=ASSETS/'reset_probes'/os.environ['SLURM_JOB_ID'];out.mkdir(parents=True,exist_ok=False)
    from simulator_logging import prepare_simulator_logging
    prepare_simulator_logging(out/'logging')
    from bind_egl_cuda import bind_egl_to_current_cuda
    binding=bind_egl_to_current_cuda(out/'binding')
    sys.path.insert(0,str(ROOT/'phase1/vendor/LIBERO'));os.environ['LIBERO_CONFIG_PATH']=str(ROOT/'phase1/configs/libero')
    from libero.libero import benchmark,get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    from robosuite.utils.transform_utils import quat2axisangle
    import libero.libero.envs.env_wrapper as wrapper
    suite=benchmark.get_benchmark_dict()['libero_10']();records=[]
    cases=json.loads((ROOT/'alignment/v87_clean_control/plan.json').read_text())['cases']
    for cid in p['case_ids']:
        c=next(c for c in cases if c['case_id']==cid);task=next(suite.get_task(i) for i in range(suite.n_tasks) if suite.get_task(i).name==c['spec']['base_task_name'])
        expected=json.loads(Path(c['canonical_start_reference']).read_text())
        fixture=SHARED/'assets/cosmos_visual_alignment/v68_interface_audit/initial_observations'/(cid+'.npz')
        baseline=np.load(fixture,allow_pickle=False) if fixture.exists() else None
        for repeat in range(2):
            np.random.seed(7);torch.manual_seed(7);torch.cuda.manual_seed_all(7)
            env=OffScreenRenderEnv(bddl_file_name=str(Path(get_libero_path('bddl_files'))/task.problem_folder/task.bddl_file),camera_heights=256,camera_widths=256)
            try:
                env.seed(7);env.reset();init=Path(get_libero_path('init_states'))/task.problem_folder/task.init_states_file
                raw=torch.load(init,map_location='cpu',weights_only=False)[c['spec']['init_state_id']]
                obs=env.set_init_state(raw)
                for _ in range(10):obs,_,_,_=env.step([0,0,0,0,0,0,-1])
                image=np.ascontiguousarray(obs['agentview_image'][::-1,::-1]);wrist=np.ascontiguousarray(obs['robot0_eye_in_hand_image'][::-1,::-1])
                proprio=np.concatenate([obs['robot0_eef_pos'],quat2axisangle(obs['robot0_eef_quat']),obs['robot0_gripper_qpos']]).astype(np.float32)
                sim=env.sim.get_state().flatten()
                actual=dict(image_sha256=ah(image),wrist_sha256=ah(wrist),proprio_sha256=ah(proprio),instruction=task.language,post_warmup_simulator_state_sha256=ah(sim))
                filename=out/(cid+f'_repeat{repeat}.npz')
                np.savez_compressed(filename,image=image,wrist_image=wrist,proprio=proprio,simulator_state=sim,instruction=np.array(task.language))
                diffs={}
                if baseline is not None:
                    for k,v in [('image',image),('wrist_image',wrist),('proprio',proprio)]:
                        a=baseline[k];delta=v.astype(np.float64)-a.astype(np.float64)
                        diffs[k]=dict(reference_dtype=str(a.dtype),actual_dtype=str(v.dtype),shape=list(v.shape),
                             exact=np.array_equal(a,v),byte_exact=ah(a)==ah(v),different_elements=int(np.count_nonzero(delta)),
                             max_abs=float(np.max(np.abs(delta))),mean_abs=float(np.mean(np.abs(delta))))
                from OpenGL.GL import glGetString,GL_RENDERER,GL_VERSION,GL_VENDOR
                opengl={n:(glGetString(flag) or b'').decode(errors='replace') for n,flag in [('vendor',GL_VENDOR),('renderer',GL_RENDERER),('version',GL_VERSION)]}
                fields={k:actual[k]==expected[k] for k in expected}
                row=dict(case_id=cid,repeat=repeat,actual=actual,expected=expected,field_exact=fields,passed=all(fields.values()),
                         raw_initial_state_sha256=ah(np.asarray(raw,dtype=np.float64)),pixel_and_proprio_differences=diffs,
                         fixture=str(fixture) if baseline is not None else None,current=str(filename),policy_actions=0,OpenGL=opengl,
                         environment_wrapper_source=str(Path(wrapper.__file__).resolve()))
                records.append(row);write(out/'progress.json',dict(status='running_zero_action_diagnostic',records=records,policy_actions=0))
                print(json.dumps(row),flush=True)
            finally:env.close()
        if baseline is not None:baseline.close()
    result=dict(status='completed_zero_action_input_diagnostic',utc=now(),GPU_job=os.environ['SLURM_JOB_ID'],node=os.environ.get('SLURMD_NODENAME'),
                records=records,all_exact=all(r['passed'] for r in records),binding=binding,capacity=capacity,
                policy_actions=0,new_rollouts=0,new_training_updates=0,plan_sha256=p['identity_sha256'])
    write(out/'completed.json',result);write(BASE/('probe_'+os.environ['SLURM_JOB_ID']+'.json'),dict(results=str(out),source_sha256=sha(out/'completed.json'),all_exact=result['all_exact']))

if __name__=='__main__':main()
