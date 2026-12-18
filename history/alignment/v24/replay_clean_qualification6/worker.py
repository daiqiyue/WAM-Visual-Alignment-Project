"""Fresh-process replay; probe copies complete data to a separate clean renderer."""
import argparse
from contextlib import contextmanager
import datetime
import os
from pathlib import Path
import random
import re
import sys
import time
import traceback
import numpy as np
from .common import HERE,ROOT,gate,read,sha,write_new


@contextmanager
def preserve_rng(torch):
    state=(random.getstate(),np.random.get_state(),torch.get_rng_state(),torch.cuda.get_rng_state_all())
    try:yield
    finally:
        random.setstate(state[0]);np.random.set_state(state[1]);torch.set_rng_state(state[2]);torch.cuda.set_rng_state_all(state[3])


def main():
    p=argparse.ArgumentParser();p.add_argument('--pass-name',choices=['control','canonical_control','probe'],required=True);args=p.parse_args()
    plan=gate();assert os.environ.get('SLURM_JOB_ID')
    output=HERE/'outputs'/args.pass_name;output.mkdir(exist_ok=False)
    result=dict(state='running',GPU_job=os.environ['SLURM_JOB_ID'],plan_sha256=plan['identity_sha256'],
        pass_name=args.pass_name,policy_models_loaded=0,new_policy_inference_calls=0,recorded_steps=0,
        canonical_after_copy_physics_steps=0,physical_probe_checks=[],new_independent_policy_rollouts=0)
    env=clean=None;probe=None;started=time.monotonic()
    try:
        sys.path.insert(0,str(ROOT/'alignment/vendor/LIBERO-plus'))
        from bind_egl_cuda import bind_egl_to_current_cuda
        result['GPU_binding']=bind_egl_to_current_cuda(output/'binding')
        import torch
        torch.set_num_threads(8)
        from libero.libero.envs import OffScreenRenderEnv
        from robosuite.utils.transform_utils import quat2axisangle
        import libero.libero.envs.env_wrapper as wrapper
        assert 'alignment/vendor/LIBERO-plus' in str(Path(wrapper.__file__).resolve())
        from .full_data import physics_equal,copy_full_data,snapshot,exact_snapshot
        def vector(obs):
            return np.concatenate([obs['robot0_eef_pos'],quat2axisangle(obs['robot0_eef_quat']),obs['robot0_gripper_qpos']]).astype(np.float32)
        def views(obs):return np.stack([np.ascontiguousarray(obs[k][::-1,::-1]) for k in ['agentview_image','robot0_eye_in_hand_image']])
        def hashes(obs):
            import hashlib
            rgb=views(obs)
            return dict(image_sha256=hashlib.sha256(rgb[0].tobytes()).hexdigest(),wrist_sha256=hashlib.sha256(rgb[1].tobytes()).hexdigest(),
                proprio_sha256=hashlib.sha256(vector(obs).tobytes()).hexdigest(),instruction=instruction)
        source=Path(plan['source_directory']);spec=plan['case']['spec'];seed=spec['policy_seed']
        instruction=re.search(r'\(:language\s+(.*?)\)',Path(plan['observed_bddl']).read_text()).group(1)
        np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
        env=OffScreenRenderEnv(bddl_file_name=plan['canonical_bddl'] if args.pass_name=='canonical_control' else plan['observed_bddl'],camera_heights=256,camera_widths=256)
        env.seed(seed);env.reset()
        native=ROOT/'alignment/vendor/LIBERO-plus/libero/libero'
        initial=torch.load(native/'init_files/libero_10'/(spec['base_task_name']+'.pruned_init'),map_location='cpu',weights_only=False)
        obs=env.set_init_state(initial[spec.get('init_state_id',0)])
        if args.pass_name=='probe':
            with preserve_rng(torch):
                np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
                clean=OffScreenRenderEnv(bddl_file_name=plan['canonical_bddl'],camera_heights=256,camera_widths=256)
                clean.seed(seed);clean.reset()
            checks=physics_equal(env.sim.model._model,clean.sim.model._model)
            result['physical_model_checks']=checks
            assert all(checks.values()),[k for k,v in checks.items() if not v]
            from .sensor_probe import SensorTimeProbe
            from robosuite.utils.observables import NO_CORRUPTION,NO_FILTER
            for system in [env,clean]:
                for key in ['robot0_eef_pos','robot0_eef_quat','robot0_gripper_qpos','agentview_image','robot0_eye_in_hand_image']:
                    observable=system.env._observables[key]
                    assert observable._corrupter is NO_CORRUPTION and observable._filter is NO_FILTER
            probe=SensorTimeProbe(env,clean,lambda:preserve_rng(torch));probe.install();probe.active=0
        for _ in range(10):obs,_,_,_=env.step([0,0,0,0,0,0,-1])
        if probe is not None:probe.active=None
        expected_state=np.load(source/'initial_sim_state.npy',allow_pickle=False)
        result['initial_flat_state_exact']=bool(np.array_equal(env.get_sim_state(),expected_state))
        result['actual_initial_hashes']=hashes(obs)
        result['expected_initial_hashes']=read((Path(plan['clean_reference_directory']) if args.pass_name=='canonical_control' else source)/'first_input.json')
        np.savez_compressed(output/'actual_initial_observation.npz',RGB=views(obs),proprio=vector(obs))
        assert result['initial_flat_state_exact']
        if args.pass_name=='canonical_control':
            assert all(result['actual_initial_hashes'][k]==result['expected_initial_hashes'][k] for k in ['wrist_sha256','proprio_sha256','instruction'])
            result['historical_clean_external_hash_exact']=bool(result['actual_initial_hashes']['image_sha256']==result['expected_initial_hashes']['image_sha256'])
            result['historical_clean_nonexternal_inputs_exact']=True
        else:
            assert result['actual_initial_hashes']==result['expected_initial_hashes']
            result['original_initial_state_and_all_inputs_exact']=True
        result['camera_model']={k:getattr(env.sim.model._model,k).tolist() for k in ['cam_pos','cam_quat','cam_fovy','cam_bodyid','cam_mode','cam_targetbodyid']}
        actions=np.load(source/'actions.npy',allow_pickle=False)
        states=[env.get_sim_state().copy()];steps=[];rgb=[];clean_rgb=[];proprio=[]
        observed_success_step=None;observed_done_step=None
        for step,action in enumerate(actions):
            if step in plan['capture_steps']:
                steps.append(step);rgb.append(views(obs));proprio.append(vector(obs))
                if clean is not None:
                    before=snapshot(env.sim.data._data);flat=env.get_sim_state().copy()
                    canonical=probe.capture(step,obs)
                    assert exact_snapshot(env.sim.data._data,before) and np.array_equal(env.get_sim_state(),flat)
                    assert np.array_equal(vector(canonical),vector(obs))
                    if step==0:
                        result['actual_canonical_initial_hashes']=hashes(canonical)
                        result['expected_canonical_initial_hashes']=read(HERE/'outputs/canonical_control/result.json')['actual_initial_hashes']
                        np.savez_compressed(output/'actual_canonical_initial_observation.npz',RGB=views(canonical),proprio=vector(canonical))
                        assert result['actual_canonical_initial_hashes']==result['expected_canonical_initial_hashes']
                    clean_rgb.append(views(canonical))
                    current={k:probe.originals[k](dict(env.env._obs_cache)) for k in ['robot0_eef_pos','robot0_eef_quat','robot0_gripper_qpos']}
                    assert exact_snapshot(env.sim.data._data,before)
                    result['physical_probe_checks'].append(dict(step=step,source_all_checked_data_unchanged=True,
                        proprio_and_actual_camera_pose_exact=True,canonical_current_only=True,
                        sensor_times={k:v['source_time'] for k,v in probe.buffers[step].items()},
                        end_data_time=float(env.sim.data.time),native_cached_proprio=vector(obs).tolist(),
                        recomputed_at_end_proprio=vector(current).tolist(),
                        end_vs_native_cached_proprio_max_abs=float(np.max(np.abs(vector(current)-vector(obs)))),
                        sampling_time_copy_checks=sum(r['preaction']==step for r in probe.checks)))
            if probe is not None:probe.active=step+1 if step+1 in plan['capture_steps'] else None
            obs,_,done,_=env.step(action.tolist())
            if probe is not None:probe.active=None
            states.append(env.get_sim_state().copy());result['recorded_steps']=step+1
            success=bool(env.check_success())
            if success and observed_success_step is None:observed_success_step=step+1
            if done and observed_done_step is None:observed_done_step=step+1
            if done or success:assert step+1==len(actions),'Replay terminated at a different step';break
        expected=plan['expected_metadata'];assert result['recorded_steps']==expected['steps']==len(actions)
        assert bool(success)==bool(expected['success'])
        assert steps==plan['capture_steps']
        path=output/'replay.npz'
        np.savez_compressed(path,states=np.stack(states),capture_steps=np.asarray(steps),RGB=np.stack(rgb),
            proprio=np.stack(proprio),canonical_RGB=np.stack(clean_rgb) if clean_rgb else np.empty((0,),np.uint8))
        result.update(state='completed_recorded_action_replay',recorded_success=bool(success),
            first_replay_success_step=observed_success_step,first_replay_done_step=observed_done_step,
            recorded_termination_matches=True,array_path=str(path.resolve()),array_sha256=sha(path),
            original_results_unchanged=True)
    except Exception:
        result.update(state='failed_qualification',error=traceback.format_exc());raise
    finally:
        result['seconds']=time.monotonic()-started
        write_new(output/'result.json',result)
        if probe is not None:probe.close()
        if clean is not None:clean.close()
        if env is not None:env.close()
    print({k:v for k,v in result.items() if k not in ['GPU_binding','physical_model_checks','physical_probe_checks']},flush=True)


if __name__=='__main__':main()
