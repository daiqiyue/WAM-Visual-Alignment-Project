"""Shadow the actual original corruption while replaying one archived trajectory."""

from argparse import ArgumentParser
import hashlib
import os
from pathlib import Path
from statistics import median
import sys
import time

import numpy as np

from v33.common import ROOT, SHARED, allocation, digest, now, sha, write

from .exact_glass import build_fast, same_rng
from .verify_cpu import BASE, VENDOR, read


PLAN=BASE/'replay_plan.json'
CASE='plus_t01_c2_v0_i07'


def freeze():
    assert not PLAN.exists()
    cpu=read(BASE/'cpu_verified.json')
    evidence=read(cpu['path'])
    assert sha(cpu['path'])==cpu['sha256'] and evidence['status']=='cpu_vendor_glass_rgb_and_rng_exact'
    assert evidence['frames']==50 and all(r['byte_exact'] and r['rng_exact'] for r in evidence['rows'])
    protocol_path=ROOT/'alignment/v110_key_selected_evaluation/evaluation_protocol.json'
    case=next(c for c in read(protocol_path)['cases'] if c['case_id']==CASE)
    root=SHARED/'assets/cosmos_visual_alignment/v121_adapter_interpolation/rollouts/plus'/CASE
    existing=read(root/'metadata.json')
    assert existing['status']=='completed' and existing['steps']==520 and existing['success'] is False
    assert case['spec']['name'].endswith('_noise_48')
    assert sha(case['canonical_start_reference'])==case['canonical_reference_sha256']
    paths=(BASE/'replay_gpu.py',BASE/'REPLAY_GPU.sbatch',BASE/'exact_glass.py',VENDOR,
           ROOT/'alignment/scripts/evaluate_plus.py',protocol_path,Path(cpu['path']),Path(evidence['library']),
           root/'metadata.json',root/'actions.npy',root/'initial_sim_state.npy')
    p=dict(utc=now(),case=case,existing_result=str(root/'metadata.json'),existing_actions=str(root/'actions.npy'),
           existing_sim_state=str(root/'initial_sim_state.npy'),library=evidence['library'],
           sources={str(path):sha(path) for path in paths},scored_rollouts=0,
           role='520 existing executed actions, original and new glass on each identical actual simulator image')
    p['identity_sha256']=digest(p)
    write(PLAN,p)
    return p


def checked():
    p=read(PLAN)
    assert p['identity_sha256']==digest({k:v for k,v in p.items() if k!='identity_sha256'})
    assert all(sha(path)==value for path,value in p['sources'].items())
    return p


def array_hash(value):
    return hashlib.sha256(np.asarray(value).tobytes()).hexdigest()


def run():
    import torch
    from bind_egl_cuda import bind_egl_to_current_cuda
    from simulator_logging import prepare_simulator_logging

    device=allocation()
    assert 'H100' in torch.cuda.get_device_name().upper()
    p=checked()
    job=os.environ['SLURM_JOB_ID']
    out=BASE/f'GPU_{job}'
    out.mkdir()
    package=ROOT/'alignment/vendor/LIBERO-plus'
    os.environ['LIBERO_CONFIG_PATH']=str(ROOT/'alignment/configs/libero_plus')
    sys.path.insert(0,str(package))
    prepare_simulator_logging(out/'logging')
    binding=bind_egl_to_current_cuda(out/'binding')
    import libero.libero.envs as environments
    import libero.libero.envs.env_wrapper as wrapper
    import evaluate_plus

    assert Path(wrapper.__file__).resolve()==VENDOR.resolve()
    torch.set_num_threads(8)
    np_actions=np.load(p['existing_actions'],allow_pickle=False)
    assert np_actions.shape==(520,7) and np.isfinite(np_actions).all()
    assert np.isin(np_actions[:,6],[-1,1]).all()
    expected=read(p['case']['canonical_start_reference'])
    sim=np.load(p['existing_sim_state'],allow_pickle=False)
    old_glass=wrapper.glass_blur
    fast=build_fast(p['library'],old_glass)
    calls=[]

    def shadow(image,severity=1):
        assert severity==8
        prior=np.random.get_state()
        begin=time.perf_counter()
        a=old_glass(image,severity)
        original=time.perf_counter()-begin
        original_after=np.random.get_state()
        np.random.set_state(prior)
        begin=time.perf_counter()
        b=fast(image,severity)
        accelerated=time.perf_counter()-begin
        assert a.shape==b.shape and a.dtype==b.dtype and a.tobytes()==b.tobytes()
        assert same_rng(original_after,np.random.get_state())
        calls.append(dict(output_sha256=array_hash(b),old_seconds=original,new_seconds=accelerated))
        if len(calls)%50==0:
            write(out/'progress.json',dict(utc=now(),verified_corruptions=len(calls),new_scored_rollouts=0))
        return b

    class Replayer:
        env=None
        chunks=0

        def action(self,current,seed):
            assert seed==p['case']['spec']['policy_seed']
            if self.chunks==0:
                actual=dict(image_sha256=array_hash(current.image),wrist_sha256=array_hash(current.wrist_image),
                            proprio_sha256=array_hash(current.proprio),instruction=current.instruction,
                            post_warmup_simulator_state_sha256=array_hash(self.env.sim.get_state().flatten()))
                assert actual==expected and np.array_equal(self.env.sim.get_state().flatten(),sim), actual
                write(out/'first_observation.json',actual)
            begin=8*self.chunks
            chunk=np_actions[begin:begin+8].copy()
            assert chunk.shape==(8,7)
            chunk[:,6]=(1-chunk[:,6])/2
            self.chunks+=1
            return chunk

    actor=Replayer()

    class ObservedEnvironment(environments.OffScreenRenderEnv):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            actor.env=self

    wrapper.glass_blur=shadow
    environments.OffScreenRenderEnv=ObservedEnvironment
    # The normal scorer records video for failed trajectories. This unscored
    # replay keeps hashes and actions only, with no change to simulation steps.
    evaluate_plus.mp4=lambda dest,frames,fps: None
    replay=out/'replay'
    replay.mkdir()
    try:
        result=evaluate_plus.run(actor,p['case']['spec'],replay,record_video=False)
    finally:
        wrapper.glass_blur=old_glass
    original=read(p['existing_result'])
    assert result['status']=='completed' and result['steps']==original['steps']==520
    assert result['success']==original['success'] and result['termination_reason']==original['termination_reason']
    assert np.array_equal(np.load(replay/'actions.npy',allow_pickle=False),np_actions)
    assert actor.chunks==65 and len(calls)>=530
    write(out/'completed.json',dict(utc=now(),status='whole_archived_glass_trajectory_shadow_exact',GPU_job=job,
          node=device['NodeList'],binding=binding,plan_sha256=p['identity_sha256'],case=CASE,actual_steps=520,
          verified_corruptions=len(calls),median_original_seconds=median(x['old_seconds'] for x in calls),
          median_replay_seconds=median(x['new_seconds'] for x in calls),all_actions_equal=True,
          original_termination_equal=True,new_scored_rollouts=0,rows=calls))


if __name__=='__main__':
    a=ArgumentParser()
    a.add_argument('--freeze',action='store_true')
    freeze() if a.parse_args().freeze else run()
