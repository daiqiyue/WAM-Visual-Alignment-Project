"""Original OOD dynamics; change only policy-read current RGB after recorded prefix128."""
import argparse
import datetime
import hashlib
import os
from pathlib import Path
import re
import sys
import time
import traceback
import numpy as np
from .common import HERE,ROOT,gate,read,sha,write_new


def trial(rt,policy,case,condition,parent,plan):
    import torch
    from libero.libero.envs import OffScreenRenderEnv
    from robosuite.utils.transform_utils import quat2axisangle
    from robosuite.utils.observables import NO_CORRUPTION,NO_FILTER
    from v24.replay_clean_qualification6.full_data import physics_equal
    from v24.semantic_visibility_fix3.semantic_probe import SemanticSensorTimeProbe as SensorTimeProbe,KEYS
    from v24.replay_clean_qualification6.worker import preserve_rng
    from wrappers.models import CurrentObservation
    from v6.checkpoint import rng
    from run_diagnostic import mp4
    dest=parent/condition;dest.mkdir(exist_ok=False)
    result=dict(state='running',condition=condition,setting=case['setting'],case_id=case['case_id'],
                task_index=case['task_index'],GPU_job=os.environ['SLURM_JOB_ID'],plan_sha256=plan['identity_sha256'],
                prefix_steps=128,new_policy_calls=0,success=None,termination_reason=None,
                role=plan['role'],training_updates=0,formal_or_reserved=False)
    source=Path(case['source_directory']);spec=case['spec']
    commands=np.load(source/'actions.npy',allow_pickle=False)
    old_trace=[__import__('json').loads(line) for line in (source/'action_trace.jsonl').read_text().splitlines()] if condition=='native' else None
    instruction=re.search(r'\(:language\s+(.*?)\)',Path(case['observed_bddl']).read_text()).group(1)
    def vector(obs):return np.concatenate([obs['robot0_eef_pos'],quat2axisangle(obs['robot0_eef_quat']),obs['robot0_gripper_qpos']]).astype(np.float32)
    def views(obs):return np.stack([np.ascontiguousarray(obs[k][::-1,::-1]) for k in ['agentview_image','robot0_eye_in_hand_image']])
    def hashes(obs):
        rgb=views(obs)
        return dict(image_sha256=hashlib.sha256(rgb[0].tobytes()).hexdigest(),wrist_sha256=hashlib.sha256(rgb[1].tobytes()).hexdigest(),
                    proprio_sha256=hashlib.sha256(vector(obs).tobytes()).hexdigest(),instruction=instruction)
    env=clean=probe=None;started=time.monotonic();physical_frames=[];input_frames=[];actions=[];trace=[];states=[]
    try:
        import random
        random.seed(7)
        reset=policy.reset();assert policy.calls==0 and len(rt.reference_cache)==0
        env=OffScreenRenderEnv(bddl_file_name=case['observed_bddl'],camera_heights=256,camera_widths=256)
        env.seed(7);env.reset();assert env.noise==0
        initial=torch.load(case['initial_file'],map_location='cpu',weights_only=False)
        obs=env.set_init_state(initial[spec.get('init_state_id',0)])
        with preserve_rng(torch):
            np.random.seed(7);torch.manual_seed(7);torch.cuda.manual_seed_all(7)
            clean=OffScreenRenderEnv(bddl_file_name=case['canonical_bddl'],camera_heights=256,camera_widths=256)
            clean.seed(7);clean.reset()
        checks=physics_equal(env.sim.model._model,clean.sim.model._model)
        assert all(checks.values()),[k for k,v in checks.items() if not v]
        for system in [env,clean]:
            for key in KEYS:
                o=system.env._observables[key]
                assert o._corrupter is NO_CORRUPTION and o._filter is NO_FILTER
        probe=SensorTimeProbe(env,clean,lambda:preserve_rng(torch));probe.install()
        for _ in range(10):obs,_,_,_=env.step([0,0,0,0,0,0,-1])
        assert np.array_equal(env.get_sim_state(),np.load(source/'initial_sim_state.npy',allow_pickle=False))
        assert hashes(obs)==read(source/'first_input.json')
        result['historical_initial_physics_and_all_inputs_exact']=True
        states=[env.get_sim_state().copy()]
        for step in range(128):
            probe.active=128 if step+1==128 else None
            obs,_,done,_=env.step(commands[step].tolist());probe.active=None
            assert not done and not env.check_success(),'Recorded prefix unexpectedly terminated'
            states.append(env.get_sim_state().copy());actions.append(commands[step].copy())
        canonical=probe.capture(128,obs)
        assert np.array_equal(vector(obs),vector(canonical))
        np.savez_compressed(dest/'branch_start.npz',prefix_states=np.stack(states),RGB=views(obs),
                            canonical_RGB=views(canonical),proprio=vector(obs))
        torch.save(rng(),dest/'branch_start_RNG.pt')
        policy.calls=16
        result['reset_record']=reset;result['absolute_counter_at_branch']=16
        for step in range(128,520):
            rgb=views(obs)
            if step%8==0:
                canonical=probe.capture(step,obs)
                assert np.array_equal(vector(obs),vector(canonical))
                input_rgb=rgb if condition=='native' else views(canonical)
                current=CurrentObservation(input_rgb[0].copy(),input_rgb[1].copy(),vector(obs).copy(),instruction)
                chunk_index=step//8;assert policy.calls==chunk_index
                # The original evaluator used a separate renderer process; model calls must not perturb its RNG.
                with preserve_rng(torch):chunk=policy.action(current,7)
                assert chunk.shape==(8,7) and np.isfinite(chunk).all()
                chunk_hash=hashlib.sha256(chunk.tobytes()).hexdigest()
                if condition=='native':assert chunk_hash==old_trace[chunk_index]['action_sha256'],'Native raw chunk mismatch at'+str(step)
                trace.append(dict(step=step,chunk=chunk_index,video_seed=7+chunk_index,action_seed=8+chunk_index,
                                  action_sha256=chunk_hash,original_raw_chunk_exact=condition=='native'))
                result['new_policy_calls']+=1
            physical_frames.append(np.concatenate(list(rgb),axis=1))
            # The image supplied at the latest replan is recorded once per chunk, not a synthetic video.
            if step%8==0:input_frames.append(np.concatenate(list(input_rgb),axis=1))
            action=np.array(chunk[step%8],copy=True);action[6]=1 if action[6]<.5 else -1
            probe.active=step+1 if (step+1)%8==0 else None
            obs,_,done,_=env.step(action.tolist());probe.active=None
            actions.append(action);states.append(env.get_sim_state().copy());result['absolute_steps']=step+1
            success=bool(env.check_success())
            if done or success:
                result.update(success=success,termination_reason='simulator_success' if success else 'simulator_done');break
        else:result.update(success=False,termination_reason='520_step_limit')
        if condition=='native':
            expected=read(source/'metadata.json')
            assert result['absolute_steps']==expected['steps'] and result['success']==expected['success']
            assert np.array_equal(np.asarray(actions),commands)
            result['all_historical_raw_suffix_chunks_and_all_executed_commands_exact']=True
        write_new(dest/'semantic_camera_events.json',probe.semantic_checks)
        result['semantic_site_links']=probe.links
        result['semantic_visual_state_preserved']=True
        result.update(state='completed_conditional_development_rollout',physical_model_checks=len(checks),
                      current_only_probe_checks=len(probe.checks),source_unchanged_by_probe=True,
                      seed_rule='absolute video7+step//8, action8+step//8; no prefix policy sampling',
                      teacher_loaded=False,privileged_current_renderer=True)
        path=dest/'arrays.npz';np.savez_compressed(path,states=np.stack(states),actions=np.asarray(actions))
        result['arrays_sha256']=sha(path);result['branch_start_sha256']=sha(dest/'branch_start.npz')
        write_new(dest/'action_trace.json',trace)
    except Exception:
        result.update(state='infrastructure_or_protocol_error',error=traceback.format_exc());raise
    finally:
        result['seconds']=time.monotonic()-started
        write_new(dest/'result.json',result)
        if physical_frames:mp4(dest/'physical_OOD_suffix.mp4',physical_frames,20)
        if input_frames:mp4(dest/'actual_replan_inputs.mp4',input_frames,2.5)
        if probe is not None:probe.close()
        if clean is not None:clean.close()
        if env is not None:env.close()
    print({k:v for k,v in result.items() if k not in ['reset_record']},flush=True)
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--setting',choices=['uniform_memory','velocity_memory'],required=True)
    p.add_argument('--task-index',type=int,choices=range(10),default=0);p.add_argument('--check-only',action='store_true');args=p.parse_args()
    plan=gate()
    assert read(HERE.parent/'evidence/audit_admission.json')['passed']
    case=next(c for c in plan['cases'] if c['setting']==args.setting and c['task_index']==args.task_index)
    if args.check_only:print(dict(source_and_replay_qualification_admitted=True,setting=args.setting,task=args.task_index,new_rollout_completed=False));return
    assert os.environ.get('SLURM_JOB_ID')
    parent=HERE/'outputs'/args.setting/f'task{args.task_index:02d}';parent.mkdir(parents=True,exist_ok=False)
    sys.path.insert(0,str(ROOT/'alignment/vendor/LIBERO-plus'))
    from bind_egl_cuda import bind_egl_to_current_cuda
    binding=bind_egl_to_current_cuda(parent/'binding')
    import torch
    torch.set_num_threads(8);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    if args.setting=='velocity_memory':from v24.evaluation.evaluator import runtime,checked_load
    else:from v21.evaluation.evaluator import runtime,checked_load
    from v3.evaluate import Policy
    model=next(m for m in plan['models'] if m['setting']==args.setting)
    rt=runtime(parent,model['mode'],0,False);payload=checked_load(model['checkpoint'],rt)
    rt.model.eval().requires_grad_(False);assert rt.teacher is None
    versions={n:p._version for n,p in rt.model.named_parameters()}
    policy=Policy(rt)
    for condition in plan['conditions']:trial(rt,policy,case,condition,parent,plan)
    assert versions=={n:p._version for n,p in rt.model.named_parameters()}
    own=dict(rt.model.named_parameters())
    assert all(torch.equal(own[n].detach().cpu(),v) for n,v in payload['parameters'].items())
    gate()
    write_new(parent/'completed.json',dict(passed=True,setting=args.setting,task_index=args.task_index,
              GPU_job=os.environ['SLURM_JOB_ID'],plan_sha256=plan['identity_sha256'],checkpoint_sha256=model['sha256'],
              all336_loaded_parameters_and_all_versions_unchanged=True,new_conditional_rollouts=1,training_updates=0))


if __name__=='__main__':main()
