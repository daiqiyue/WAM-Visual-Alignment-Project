"""Full-policy C0 parity, sixteen updates, exact nonzero restore and deployment.

No automatic pilot/main training or simulator rollout is admitted by this file.
"""
import argparse
import json
import os
import random
import traceback
from pathlib import Path

import numpy as np
import torch
from torch import nn

from v33.common import ROOT, SHARED, sha, digest, write, now, allocation
from v6.runtime import Runtime as OriginalRuntime
from v6.data import Windows
from v6.checkpoint import rng
from v34.verify_training import same_values
from v34 import safe_storage
from v67_arps.update import update, validate
from v67_arps.utils import fingerprint, snapshot
from v84_head_fit.checkpoint import save, load, cpu_copy
from v83_policy_head_integration.checkpoint import named_trainables
from v3.evaluate import Policy
from v90_parallel_predictive_policy.runtime import Runtime, optimizer

BASE = ROOT/'alignment/v91_parallel_predictive_qualification'
ASSETS = SHARED/'assets/cosmos_visual_alignment/v91_parallel_predictive_qualification'


class OriginalPolicyProxy:
    """Same C0 objects, unmodified original physical-action implementation."""
    def __init__(self, runtime):
        self.model=nn.Module();self.model.action_model=runtime.model.action_model.base
        self.action_conditioning_pass=runtime.action_conditioning_pass
        self.adapter=runtime.adapter
    def memories(self, features, current):
        with torch.autocast('cuda',dtype=torch.bfloat16):
            return self.model.action_model.bridge(features)
    def predict_action(self, current, seed):
        return OriginalRuntime.predict_action(self,current,seed)


def full_state(runtime,opt):
    return dict(parameters={n:q.detach().cpu().clone() for n,q in named_trainables(runtime).items()},
                optimizer=cpu_copy(opt.state_dict()),rng=cpu_copy(rng()))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--arm',choices=['none','current','future'],required=True)
    arm=parser.parse_args().arm
    resources=allocation();torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    p=json.loads((BASE/'plan.json').read_text())
    assert p['identity_sha256']==digest({k:v for k,v in p.items() if k!='identity_sha256'})
    for f,h in p['sources'].items():assert sha(ROOT/f)==h,f
    assert json.loads((ROOT/p['prerequisite']).read_text())['status']=='completed_GPU_CPU_verified_zero_updates_only'
    assert json.loads((ROOT/'alignment/v90_parallel_predictive_policy/CPU_completed.json').read_text())['status']=='completed_CPU_policy_wrapper_fixture'
    safe_storage.BASE=BASE
    # One conservative reservation includes ALL three qualifications and atomic peaks.
    capacity=safe_storage.storage_check(p['all_arms_reserved_new_bytes'])
    out=ASSETS/arm/('GPU_'+os.environ['SLURM_JOB_ID']);assert not out.exists();out.mkdir(parents=True)
    snapshot(out,p)
    write(BASE/(arm+'_status.json'),dict(status='running',GPU_job=os.environ['SLURM_JOB_ID'],retained_updates=0,phase='loading_new_C0'))
    random.seed(0);np.random.seed(0);torch.manual_seed(0);torch.cuda.manual_seed_all(0)
    rt=Runtime(out/'runtime',arm,0,inference=False)
    common=fingerprint(rt.model)
    train,val=Windows('train'),Windows('validation')
    assert not {e['episode_index'] for e in train.episodes}&{e['episode_index'] for e in val.episodes}
    original=OriginalPolicyProxy(rt)
    initial_pairs=[]
    for item in [train.get(0),val.get(0)]:
        a=original.predict_action(item['current'],81)
        b=rt.predict_action(item['current'],81)
        assert np.array_equal(a,b) and a.shape==(8,7) and np.isfinite(b).all()
        assert rt.model.action_model.routing_trace==list(range(8))*4
        assert all(r['query_length']==9 and r['native_memory_tokens']==784 for r in rt.model.action_model.reader.trace)
        initial_pairs.append(dict(sample=item['key'],physical8x7_bitwise_exact=True,actual9queries_and784memory=True))
    del original
    opt=optimizer(rt)
    assert len(opt.state)==0
    initial=validate(rt,val,p['validation_indices']);write(out/'validation_00000.json',initial)
    rows=[]
    for index in range(16):
        # Initial action->states gradient is deliberately zero at the zero output.
        # v89 separately verified nonzero initial output and visual supervision gradients.
        row=update(rt,train,train.get(index),index,opt,p['alignment_weight'],diagnostic=False)
        rows.append(row)
        with (out/'updates.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        write(BASE/(arm+'_status.json'),dict(status='running',GPU_job=os.environ['SLURM_JOB_ID'],retained_updates=index+1,phase='bounded_restore_qualification'))
    # Validation preserves RNG; it never selects a checkpoint or expands training.
    final=validate(rt,val,p['validation_indices']);write(out/'validation_00016.json',final)
    safe_storage.storage_check(p['all_arms_reserved_new_bytes'])
    checkpoint=save(out/'checkpoint_00016.pt',rt,opt,16,train.coverage_report(),p,include_optimizer=True)
    expected=update(rt,train,train.get(16),16,opt,p['alignment_weight'])
    state_a=full_state(rt,opt)
    load(checkpoint['path'],rt,p,opt)
    actual=update(rt,train,train.get(16),16,opt,p['alignment_weight'])
    state_b=full_state(rt,opt)
    assert same_values(state_a,state_b),'Actual nonzero optimizer/RNG replay mismatch'
    for key in ['sample','action_loss','representation_loss','video_loss','grad_norm']:assert expected[key]==actual[key],key
    tensors=len(state_a['parameters']);optimizer_states=len(state_a['optimizer']['state'])
    del state_a,state_b
    load(checkpoint['path'],rt,p,opt)
    assert fingerprint(rt.model)!=common
    # Check the actual post-qualification path, not just synthetic nonzero weights.
    rt.train_mode();opt.zero_grad(set_to_none=True)
    features,_=rt.action_conditioning_pass(train.get(0)['current'],100000)
    action,states=rt.action_loss(features,train.get(0))
    gradient=torch.autograd.grad(action,states)[0]
    assert torch.isfinite(gradient).all()
    state_action_gradient=float(gradient.float().norm())
    del gradient,features,action,states
    # Restore RNG after the gradient diagnostic; no extra optimizer call occurred.
    load(checkpoint['path'],rt,p,opt)
    rt.model.eval()
    current=val.get(0)['current'];before=rt.predict_action(current,81)
    teacher,heads=rt.teacher,rt.model.state_heads
    rt.teacher=None;del rt.model.state_heads
    try:
        after=rt.predict_action(current,81)
        assert np.array_equal(before,after)
        policy=Policy(rt);reset=policy.reset()
        a=policy.action(current,7);b=policy.action(current,7)
        assert policy.calls==2 and rt.model.action_model.reader._states is None
        assert rt.model.action_model.base._memories is None
        reset2=policy.reset();c=policy.action(current,7);d=policy.action(current,7)
        assert np.array_equal(a,c) and np.array_equal(b,d) and policy.calls==2
        assert reset['reference_cache_entries_after']==reset2['reference_cache_entries_after']==0
    finally:rt.teacher=teacher;rt.model.state_heads=heads
    result=dict(status='completed_bounded16_full_policy_qualification',utc=now(),GPU_job=os.environ['SLURM_JOB_ID'],
        GPU=torch.cuda.get_device_name(),resources=resources,arm=arm,plan_sha256=p['identity_sha256'],
        common_initial_trainables_sha256=common,original_C0_physical_pairs=initial_pairs,
        retained_updates=16,total_optimizer_step_calls=18,verification_lookahead_updates=2,
        all_trainable_tensors=tensors,nonzero_optimizer_parameter_states=optimizer_states,
        parameters_optimizer_RNG_nextupdate_exact=True,cold_reconstruction_replay=False,
        checkpoint=checkpoint,initial_validation=initial['mean_action_loss'],final_validation=final['mean_action_loss'],
        initial_auxiliary=initial['mean_representation_loss'],final_auxiliary=final['mean_representation_loss'],
        actual_post16_action_to_states_gradient=state_action_gradient,
        teacher_and_loss_head_removed_physical_actions_exact=True,reset_counter_cache_RNG_replay_exact=True,
        teacher_cost=rt.teacher.cost() if rt.teacher is not None else dict(actual_encoded_clips=0),
        coverage=train.coverage_report(),new_rollouts=0,old_model_continuation=False,
        automatic_main_training_admitted=False,capacity=capacity,
        limits=['16 updates only; not a convergence/control/OOD result.',
                'Same-Runtime nonzero replay; independent cold reconstruction still untested.',
                'No simulator/IPC/physical rollout executed. Initial parity uses2clean windows.'])
    write(out/'completed.json',result)
    write(BASE/(arm+'_completed.json'),dict(status=result['status'],result=str(out/'completed.json'),sha256=sha(out/'completed.json')))
    write(BASE/(arm+'_status.json'),dict(status='GPU_completed_CPU_pending',GPU_job=os.environ['SLURM_JOB_ID'],retained_updates=16))
    print('BOUNDED16_COMPLETE',arm,checkpoint['bytes'],flush=True)


if __name__=='__main__':
    try:main()
    except Exception:
        write(BASE/('failed_'+os.environ.get('SLURM_JOB_ID','unknown')+'.json'),dict(status='failed',traceback=traceback.format_exc()))
        raise
