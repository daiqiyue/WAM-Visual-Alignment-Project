"""Compare fixed new native rerenders with real OffScreenRenderEnv observations."""
import argparse
import datetime
import json
import os
from pathlib import Path
import sys
from .cache import BASE, ROOT, sha, digest

PLAN=BASE/'evidence/environment_contract_retry3_plan.json'


def prepare():
    assert not PLAN.exists()
    native_path=BASE/'evidence/native10_retry2_plan.json';native=json.loads(native_path.read_text())
    sources=[Path(__file__),ROOT/'phase1/configs/libero/config.yaml',BASE/'environment_contract_retry3.sbatch',BASE/'cache.py',BASE/'native_retry2.py',native_path,
             ROOT/'alignment/scripts/bind_egl_cuda.py',ROOT/'alignment/v8/continue_budgeted.py',
             ROOT/'phase1/vendor/LIBERO/libero/libero/envs/env_wrapper.py',
             ROOT/'phase1/envs/models/lib/python3.10/site-packages/robosuite/environments/robot_env.py',
             ROOT/'phase1/scripts/run_diagnostic.py']
    plan=dict(status='planned_full_environment_contract_check',created_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),
              native_plan_sha256=native['identity_sha256'],selections=native['selections'],
              native_asset_dir=native['asset_dir'],output_asset_dir=str(Path(native['asset_dir']).parent/'environment_contract_retry_attempt3'),
              all_three_preselected_frames_per_task=True,cameras=native['cameras'],
              fixed_metrics=['exact_sim_state','max_abs_RGB','mean_abs_RGB','max_abs_proprio','all_four_image_flip_errors'],
              primary_transform='unchanged policy observable RGB[::-1,::-1]; no fitting a transform for acceptance',
              new_training_updates=0,new_rollouts=0,user_GPU_hour_cap=None,
              sources={str(p.relative_to(ROOT)):sha(p) for p in sources})
    plan['identity_sha256']=digest(plan);PLAN.write_text(json.dumps(plan,indent=2)+'\n')
    print(json.dumps(dict(status=plan['status'],tasks=10,states=30,RGB_images=60,identity_sha256=plan['identity_sha256'])))


def gate():
    from .native_retry2 import gate as parent_gate
    parent_gate()
    assert os.environ.get('LIBERO_CONFIG_PATH')==str(ROOT/'phase1/configs/libero'), 'Use the existing project LIBERO config'
    plan=json.loads(PLAN.read_text())
    assert digest({k:v for k,v in plan.items() if k!='identity_sha256'})==plan['identity_sha256']
    for name,expected in plan['sources'].items():assert sha(ROOT/name)==expected,name
    return plan


def run():
    plan=gate();target=BASE/'evidence/environment_contract_retry3_result.json';assert not target.exists()
    previous=json.loads((BASE/'evidence/native10_retry2_result.json').read_text())
    assert previous['status']=='completed_native10_pair_fidelity' and previous['plan_sha256']==plan['native_plan_sha256']
    import numpy as np
    from PIL import Image
    output=Path(plan['output_asset_dir']);output.mkdir(parents=True,exist_ok=False)
    result=dict(status='running',job_id=os.environ['SLURM_JOB_ID'],plan_sha256=plan['identity_sha256'],asset_dir=str(output),
                new_training_updates=0,new_rollouts=0,physics_time_stepped=False,rows=[],admitted_to_training=False,
                original_LeRobot_RGB_or_proprio_join_verified=False)
    try:
        from bind_egl_cuda import bind_egl_to_current_cuda
        result['GPU_binding']=bind_egl_to_current_cuda(output/'GPU_binding')
        sys.path.insert(0,str(ROOT/'phase1/vendor/LIBERO'))
        from libero.libero import benchmark,get_libero_path
        from libero.libero.envs import OffScreenRenderEnv
        from robosuite.utils.transform_utils import quat2axisangle
        suite=benchmark.get_benchmark_dict()['libero_10']()
        flips={'identity':lambda x:x,'vertical':lambda x:x[::-1],'horizontal':lambda x:x[:,::-1],'both':lambda x:x[::-1,::-1]}
        for selected in plan['selections']:
            task_id=next(i for i in range(suite.n_tasks) if suite.get_task(i).language.lower().strip()==selected['instruction'].lower().strip())
            task=suite.get_task(task_id)
            native_dir=Path(plan['native_asset_dir'])/f'task{selected["task_id"]:02d}_episode{selected["episode_index"]:06d}'
            with np.load(native_dir/'native_images.npz') as values:native={k:values[k].copy() for k in values.files}
            with np.load(selected['arrays_path']) as values:states=values['raw_simulator_states'].copy();mapping=values['converted_to_raw_action_indices'].copy()
            np.random.seed(20261108+selected['task_id'])
            env=OffScreenRenderEnv(bddl_file_name=str(Path(get_libero_path('bddl_files'))/task.problem_folder/task.bddl_file),camera_heights=256,camera_widths=256)
            try:
                env.seed(20261108+selected['task_id']);env.reset()
                env.reset_from_xml_string((native_dir/'rebased_model.xml').read_text())
                for frame_index,frame in enumerate(selected['frames']):
                    flat=states[int(mapping[frame])];obs=env.set_init_state(flat)
                    state_exact=bool(np.array_equal(env.get_sim_state(),flat));assert state_exact
                    proprio=np.concatenate([obs['robot0_eef_pos'],quat2axisangle(obs['robot0_eef_quat']),obs['robot0_gripper_qpos']]).astype(np.float32)
                    delta=proprio-native['proprio'][frame_index]
                    metrics={}
                    for camera,obs_key in [('agentview','agentview_image'),('robot0_eye_in_hand','robot0_eye_in_hand_image')]:
                        policy=np.ascontiguousarray(obs[obs_key][::-1,::-1]);expected=native[f'frame{frame}_{camera}_clean']
                        errors={}
                        for name,function in flips.items():
                            difference=policy.astype(np.int16)-function(expected).astype(np.int16)
                            errors[name]=dict(max_abs=int(np.abs(difference).max()),mean_abs=float(np.abs(difference).mean()),exact=bool(np.array_equal(policy,function(expected))))
                        metrics[camera]=errors
                        Image.fromarray(policy).save(output/f'task{selected["task_id"]:02d}_frame{frame}_{camera}_actual_environment.png')
                    result['rows'].append(dict(task_id=selected['task_id'],LIBERO_task_id=task_id,episode_index=selected['episode_index'],frame=frame,
                                               exact_sim_state=state_exact,max_abs_proprio=float(np.abs(delta).max()),RGB_errors=metrics))
                print(json.dumps(dict(task_id=selected['task_id'],status='measured_full_environment',states=3)),flush=True)
            finally:env.close()
        assert len(result['rows'])==30
        passed=all(row['exact_sim_state'] and row['max_abs_proprio']<=1e-6 and
                   all(errors['identity']['exact'] for errors in row['RGB_errors'].values()) for row in result['rows'])
        result.update(status='completed_environment_contract_measurement',fixed_exact_contract_pass=passed,
                      actual_environment_states=30,RGB_images=60,observed_native_to_environment_transforms=[name for name in flips if all(errors[name]['exact'] for row in result['rows'] for errors in row['RGB_errors'].values())],
                      note='The fixed identity comparison is primary. Other flip errors diagnose a possible new data generator mismatch; they do not authorize changing old policy evaluation or declaring LeRobot correspondence.')
    except Exception as error:
        import traceback
        result.update(status='failed_environment_contract_measurement',error_type=type(error).__name__,local_error=str(error)[:900],traceback=traceback.format_exc());raise
    finally:
        result['finished_UTC']=datetime.datetime.now(datetime.timezone.utc).isoformat()
        target.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k!='rows'}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--prepare',action='store_true');parser.add_argument('--check-only',action='store_true');args=parser.parse_args()
    if args.prepare:prepare()
    elif args.check_only:gate();print('Environment-contract source/allocation checks passed before GPU imports')
    else:run()
