"""Same high-LR four-window reference, with action objective absent; no benchmark."""
import json
import os
import statistics
import time
import traceback

import numpy as np
import torch
from v33.common import ROOT,SHARED,sha,digest,now,write
from v34 import safe_storage
from v34.verify_training import same_values
from v6.checkpoint import rng,save
from v6.data import Windows
from v6.readout import tensor_digest
from v67_arps.utils import fingerprint,restore_test,snapshot
from v72_native_anchor.qualify import native_parity,deployed_parity
from v72_native_anchor.core import Runtime
from v72_native_anchor.update import gradnorm
from v72_native_anchor.main_validation import validate as heldout_validation
from v76_bridge_fit_h200.probe import allocation,seed,optimizer,fit_validation

BASE=ROOT/'alignment/v79_repr_pretrain_fit'
ASSETS=SHARED/'assets/cosmos_visual_alignment/v79_repr_pretrain_fit'


def update_without_action(runtime,data,item,index,opt,weight,diagnostic=False):
    started=time.perf_counter()
    runtime.train_mode()
    opt.zero_grad(set_to_none=True)
    state=rng()
    targets=runtime.teacher.targets(item,data)
    assert same_values(state,rng())
    features,_=runtime.action_conditioning_pass(item['current'],100000+index)
    torch.manual_seed(500000+index)
    torch.cuda.manual_seed_all(500000+index)
    memories=runtime.memories(features,item['current'])
    auxiliary,details=runtime.representation_loss(memories,targets)
    actor=[p for p in runtime.model.action_model.native.parameters() if p.requires_grad]
    assert len(actor)==64
    checks=None
    if diagnostic:
        video=[p for p in runtime.e.transformer.parameters() if p.requires_grad]
        checks=dict(auxiliary_to_actual_memories=[gradnorm(auxiliary,[m]) for m in memories],
            auxiliary_to_video_LoRA=gradnorm(auxiliary,video),actor_parameters_with_auxiliary_gradient=0)
        assert all(v>0 for v in checks['auxiliary_to_actual_memories']) and checks['auxiliary_to_video_LoRA']>0
        assert all(g is None for g in torch.autograd.grad(auxiliary,actor,retain_graph=True,allow_unused=True))
    total=weight*auxiliary
    assert torch.isfinite(total)
    total.backward()
    del total,features,memories,targets
    video_value=None
    if bool(item['future_valid'].all()):
        video=runtime.video_training_pass(item['current'],item['future_rgb'],110000+index)
        assert torch.isfinite(video)
        video.backward()
        video_value=float(video.detach())
    parameters=[p for p in runtime.model.parameters() if p.requires_grad]
    assert len(parameters)==336
    assert all(p.grad is None for p in actor), 'Actor must not be trained in this capacity diagnostic'
    norm=torch.nn.utils.clip_grad_norm_(parameters,1.)
    assert torch.isfinite(norm)
    opt.step()
    torch.cuda.synchronize()
    return dict(step=index+1,sample=item['key'],episode_index=item['episode_index'],
        task_index=item['task_index'],action_loss=None,representation_loss=float(auxiliary.detach()),
        video_loss=video_value,alignment_weight=weight,grad_norm=float(norm),
        teacher_readouts=details,diagnostics=checks,seconds=time.perf_counter()-started,
        peak_allocated_bytes=torch.cuda.max_memory_allocated(),innovation_weight=0,
        action_objective_applied=False,video_objective_applied=video_value is not None)


def main():
    resources=allocation()
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    p=json.loads((BASE/'plan.json').read_text())
    assert p['identity_sha256']==digest({k:v for k,v in p.items() if k!='identity_sha256'})
    for f,expected in p['sources'].items():
        assert sha(ROOT/f)==expected,f
    reference=json.loads(open(p['joint_reference_result']).read())
    assert sha(p['joint_reference_result'])==p['joint_reference_sha256']
    safe_storage.BASE=BASE
    safe_storage.storage_check(400_000_000)
    out=ASSETS/'attempt0'
    assert not out.exists(), 'Do not overwrite or automatically retry'
    out.mkdir(parents=True)
    snapshot(out,p)
    seed()
    runtime=Runtime(out/'runtime','future')
    initial=fingerprint(runtime.model)
    assert initial==p['common_initial_trainables_sha256']
    runtime.initialization.update(capacity_probe_plan_sha256=p['identity_sha256'],action_objective=False,
        video_objective=True,not_a_benchmark_policy=True)
    anchor=tensor_digest(runtime.model.anchor_readout)
    actor=tensor_digest(runtime.model.action_model.native)
    train,validation=Windows('train'),Windows('validation')
    assert not {e['episode_index'] for e in train.episodes}&{e['episode_index'] for e in validation.episodes}
    parity=native_parity(runtime,train.get(p['train_indices'][0]))
    common=fit_validation(runtime,train,p)
    previous=json.loads(open(p['initial_fit']).read())
    assert common==previous, 'Reuse initial baseline only after all16 actual action/auxiliary measurements match'
    write(out/'initial_fit_exact.json',dict(passed=True,source=p['initial_fit'],source_sha256=sha(p['initial_fit']),
        all16_action_and_representation_points_exact=True,initial_trainables_sha256=initial))
    write(out/'fit_00000.json',common)
    opt,groups=optimizer(runtime,p['bridge_lr'])
    curves=[dict(step=0,**{k:v for k,v in common.items() if k!='samples'})]
    for i in range(p['updates']):
        item=train.get(p['train_indices'][i%4])
        row=update_without_action(runtime,train,item,i,opt,p['alignment_weight'],diagnostic=i==0)
        with (out/'updates.jsonl').open('a') as stream:
            stream.write(json.dumps(row)+'\n')
        if (i+1)%16==0:
            write(BASE/'status.json',dict(status='running',GPU_job=resources['job'],updates=i+1,
                action_objective=False,video_objective=True,not_a_benchmark_policy=True))
            print('video_plus_aux',i+1,row['representation_loss'],row['video_loss'],flush=True)
        if i+1 in p['fit_checkpoints']:
            measured=fit_validation(runtime,train,p)
            write(out/f'fit_{i+1:05d}.json',measured)
            curves.append(dict(step=i+1,**{k:v for k,v in measured.items() if k!='samples'}))
    write(out/'fit_curve.json',curves)
    final=heldout_validation(runtime,validation,list(range(142)))
    write(out/'heldout_00512.json',final)
    safe_storage.storage_check(200_000_000)
    checkpoint=BASE/'checkpoint'/'final.pt'
    checkpoint.parent.mkdir(parents=True,exist_ok=True)
    save(checkpoint,runtime,opt,512,train.coverage_report())
    restoration=restore_test(runtime,train,train.get(p['train_indices'][0]),512,opt,
        p['alignment_weight'],checkpoint,update_without_action)
    deployed=deployed_parity(runtime,validation.get(0)['current'])
    assert tensor_digest(runtime.model.action_model.native)==actor
    assert tensor_digest(runtime.model.anchor_readout)==anchor and fingerprint(runtime.model)!=initial
    actual_states=len(opt.state)
    assert actual_states==272
    result=dict(status='completed',utc=now(),plan_sha256=p['identity_sha256'],resources=resources,
        initial_trainables_sha256=initial,native_C0_parity=parity,
        initial_all16_action_auxiliary_exact=True,fit_curve=curves,
        final_heldout_action=final['mean_action_loss'],final_heldout_auxiliary=final['mean_representation_loss'],
        checkpoint=str(checkpoint.resolve()),checkpoint_sha256=sha(checkpoint),retained_optimizer_updates=512,
        restoration=restoration,deployment=deployed,coverage=train.coverage_report(),
        actor_native_parameters_unchanged=True,actor_native_sha256=actor,
        frozen_readout_unchanged=True,optimizer_states_with_updates=actual_states,
        saved_policy_tensors=336,actor_LoRA_tensors_without_optimizer_state=64,
        original_video_objective_retained=True,action_objective_removed_only=True,
        original_other_hyperparameters_unchanged=True,verification_lookahead_updates=2,
        actual_optimizer_executions=514,teacher_cost=runtime.teacher.cost(),
        reference_initial_validation=p['initial_validation'],
        joint_reference_checkpoint=reference['checkpoint'],new_rollouts=0,
        role='Representation-capacity diagnostic, not a deployable policy or OOD benchmark candidate.')
    write(out/'GPU_completed.json',result)
    write(BASE/'GPU_completed.json',dict(status='completed',result=str(out/'GPU_completed.json'),
                                        sha256=sha(out/'GPU_completed.json')))
    write(BASE/'status.json',dict(status='GPU_completed_CPU_pending',GPU_job=resources['job'],not_a_benchmark_policy=True))


if __name__=='__main__':
    try:
        main()
    except Exception:
        write(BASE/'failed.json',dict(status='failed',utc=now(),GPU_job=os.environ.get('SLURM_JOB_ID'),
                                    traceback=traceback.format_exc()))
        raise
