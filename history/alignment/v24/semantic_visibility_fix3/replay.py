"""Saved-command replay to qualify semantic visibility and audit actual input changes."""
import argparse
import hashlib
import os
from pathlib import Path
import random
import re
import sys
import time
import traceback
import numpy as np
from .common import HERE,ROOT,LEGACY,gate,read,sha,write_new


def main():
    p=argparse.ArgumentParser();p.add_argument('--setting',required=True,choices=['uniform_memory','velocity_memory'])
    p.add_argument('--task',required=True,type=int,choices=range(10));p.add_argument('--pass-name',choices=['native_base','probe'],default='probe')
    p.add_argument('--check-only',action='store_true');a=p.parse_args();plan=gate()
    case=next(c for c in plan['cases'] if c['setting']==a.setting and c['task_index']==a.task)
    if a.check_only:print(dict(source_admitted=True,setting=a.setting,task=a.task,pass_name=a.pass_name,not_yet_robot_qualified=True));return
    assert os.environ.get('SLURM_JOB_ID')
    out=HERE/'outputs'/a.setting/f'task{a.task:02d}'/a.pass_name;out.mkdir(parents=True,exist_ok=False)
    result=dict(state='running',setting=a.setting,task_index=a.task,pass_name=a.pass_name,
        GPU_job=os.environ['SLURM_JOB_ID'],plan_sha256=plan['identity_sha256'],policy_calls=0,new_policy_rollouts=0,recorded_steps=0)
    env=clean=probe=None;started=time.monotonic()
    try:
        sys.path.insert(0,str(ROOT/'alignment/vendor/LIBERO-plus'))
        from bind_egl_cuda import bind_egl_to_current_cuda
        binding=bind_egl_to_current_cuda(out/'binding')
        import torch
        from libero.libero.envs import OffScreenRenderEnv
        from robosuite.utils.transform_utils import quat2axisangle
        from v24.replay_clean_qualification6.full_data import physics_equal
        from v24.replay_clean_qualification6.worker import preserve_rng
        from .semantic_probe import SemanticSensorTimeProbe,latest_camera_checks
        torch.set_num_threads(8);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
        reference=LEGACY/'outputs'/a.setting/f'task{a.task:02d}'/'canonical_current'
        expected=read(reference/'result.json')
        with np.load(reference/'arrays.npz',allow_pickle=False) as f:states,actions=f['states'].copy(),f['actions'].copy()
        assert len(states)==len(actions)+1==expected['absolute_steps']+1
        assert np.array_equal(actions[:128],np.load(Path(case['source_directory'])/'actions.npy',allow_pickle=False)[:128])
        captures=[0,64]+list(range(128,len(actions),8))
        def vector(obs):return np.concatenate([obs['robot0_eef_pos'],quat2axisangle(obs['robot0_eef_quat']),obs['robot0_gripper_qpos']]).astype(np.float32)
        def views(obs):return np.stack([np.ascontiguousarray(obs[k][::-1,::-1]) for k in ['agentview_image','robot0_eye_in_hand_image']])
        instruction=re.search(r'\(:language\s+(.*?)\)',Path(case['observed_bddl']).read_text()).group(1)
        random.seed(7);np.random.seed(7);torch.manual_seed(7);torch.cuda.manual_seed_all(7)
        env=OffScreenRenderEnv(bddl_file_name=case['canonical_bddl'] if a.pass_name=='native_base' else case['observed_bddl'],camera_heights=256,camera_widths=256)
        env.seed(7);env.reset()
        initial=torch.load(case['initial_file'],map_location='cpu',weights_only=False)
        obs=env.set_init_state(initial[case['spec'].get('init_state_id',0)])
        if a.pass_name=='probe':
            with preserve_rng(torch):
                np.random.seed(7);torch.manual_seed(7);torch.cuda.manual_seed_all(7)
                clean=OffScreenRenderEnv(bddl_file_name=case['canonical_bddl'],camera_heights=256,camera_widths=256)
                clean.seed(7);clean.reset()
            checks=physics_equal(env.sim.model._model,clean.sim.model._model);assert all(checks.values())
            result['physical_model_checks']=len(checks)
            probe=SemanticSensorTimeProbe(env,clean,lambda:preserve_rng(torch));probe.install();probe.active=0
        for _ in range(10):obs,_,_,_=env.step([0,0,0,0,0,0,-1])
        if probe:probe.active=None
        assert np.array_equal(env.get_sim_state(),states[0])
        if a.pass_name=='probe':
            rgb=views(obs);actual=dict(image_sha256=hashlib.sha256(rgb[0].tobytes()).hexdigest(),wrist_sha256=hashlib.sha256(rgb[1].tobytes()).hexdigest(),proprio_sha256=hashlib.sha256(vector(obs).tobytes()).hexdigest(),instruction=instruction)
            assert actual==read(Path(case['source_directory'])/'first_input.json')
            result['original_OOD_initial_all_inputs_exact']=True
        source_images=[];canonical_images=[];legacy_images=[];proprios=[]
        for step,action in enumerate(actions):
            if step in captures:
                source_images.append(views(obs));proprios.append(vector(obs))
                if probe:
                    corrected=probe.capture(step,obs);assert np.array_equal(vector(obs),vector(corrected))
                    legacy=dict(corrected);legacy.update(probe.legacy_buffers[step])
                    canonical_images.append(views(corrected));legacy_images.append(views(legacy))
                    if step==128:
                        with np.load(reference/'branch_start.npz',allow_pickle=False) as f:
                            assert np.array_equal(views(legacy),f['canonical_RGB'])
                            assert np.array_equal(views(obs),f['RGB'])
                            assert np.array_equal(vector(obs),f['proprio'])
                        result['legacy_initial_branch_RGB_exact']=True
            if probe:probe.active=step+1 if step+1 in captures else None
            obs,_,done,_=env.step(action.tolist())
            if probe:probe.active=None
            assert np.array_equal(env.get_sim_state(),states[step+1]),'Physical replay mismatch at'+str(step+1)
            success=bool(env.check_success());result['recorded_steps']=step+1
            if done or success:
                assert step+1==len(actions);break
        assert result['recorded_steps']==len(actions) and success==expected['success']
        assert len(source_images)==len(captures)
        file=out/'capture_arrays.npz'
        np.savez_compressed(file,capture_steps=np.asarray(captures),source_RGB=np.stack(source_images),proprio=np.stack(proprios),
                            canonical_RGB=np.stack(canonical_images) if probe else np.empty((0,),np.uint8),
                            legacy_RGB=np.stack(legacy_images) if probe else np.empty((0,),np.uint8))
        result.update(state='completed_saved_command_semantic_replay',all_legacy_physical_states_exact=True,
            original_recorded_termination_exact=True,reference_states=len(states),arrays=str(file.resolve()),arrays_sha256=sha(file),capture_steps=captures)
        if probe:
            write_new(out/'all_semantic_sensor_events.json',probe.semantic_checks)
            semantic=latest_camera_checks(probe.semantic_checks,captures);assert len(semantic)==2*len(captures)
            active=[r for r in semantic if r['preaction']>=128]
            result.update(semantic_site_links=probe.links,actual_policy_input_pixel_changed=any(not r['legacy_and_corrected_pixels_equal'] for r in active),
                changed_policy_camera_samples=sum(not r['legacy_and_corrected_pixels_equal'] for r in active),
                total_policy_camera_samples=len(active),canonical_corrected_alpha_restored_and_source_unchanged=True)
            write_new(out/'semantic_checks.json',semantic)
            if probe.first_difference:
                d=probe.first_difference;np.savez_compressed(out/'first_difference.npz',legacy=d['legacy'],corrected=d['corrected'])
                result['first_difference_preaction']=d['preaction'];result['first_difference_camera']=d['key']
        print({k:v for k,v in result.items() if k not in ['capture_steps']},flush=True)
    except Exception:
        result.update(state='failed_semantic_replay',error=traceback.format_exc());raise
    finally:
        result['seconds']=time.monotonic()-started;write_new(out/'result.json',result)
        if probe:probe.close()
        if clean:clean.close()
        if env:env.close()


if __name__=='__main__':main()
