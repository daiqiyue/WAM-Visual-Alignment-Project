"""Only the target source changes; native FM, Memory0.1 and optimizer stay intact."""
import time
import numpy as np
import torch
from v6.checkpoint import rng,restore_rng
from v8.augmentation import augment_current
from v8.train import set_action_noise
from v8.consistency import memory_consistency
from v12.readout import capture,consistency,same_action_noise
from v16.data import augmented_cache
from v16.objective import update as moving_update,validate as moving_validate
from v19.diagnostics.fixed_C0_target_probe.reference import current_c0_H17

MODES=('native_official_aug','native_official_memory')


def fixed_update(runtime,data,item,index,optimizer,weight,diagnostic=False):
    assert runtime.fixed_C0_reference
    assert runtime.mode in MODES and weight==(0. if runtime.mode==MODES[0] else .1)
    started=time.perf_counter();torch.cuda.reset_peak_memory_stats();runtime.train_mode();optimizer.zero_grad(set_to_none=True)
    noise=index+runtime.seed*1000000
    augmented,augmeta=augmented_cache().get(item,index=index)
    features,mapping=runtime.action_conditioning_pass(item['current'],100000+noise)
    memories=runtime.memories(features,item['current'])
    fixed_reference=current_c0_H17(runtime,item['current'],100000+noise)
    target=[fixed_reference for _ in memories]
    set_action_noise(noise)
    with capture(runtime.model.action_model.native) as clean_read:clean=runtime.action_loss(memories,item)
    clean_input=clean_read.action_inputs[0]
    (.5*clean).backward();del features,memories,clean_read
    features,augmapping=runtime.action_conditioning_pass(augmented,100000+noise)
    memories=runtime.memories(features,augmented);set_action_noise(noise)
    with capture(runtime.model.action_model.native) as aug_read:augaction=runtime.action_loss(memories,item)
    assert same_action_noise(clean_input,aug_read.action_inputs[0])
    auxiliary=memory_consistency(memories,target);total=.5*augaction+weight*auxiliary
    assert torch.isfinite(total) and torch.isfinite(clean)
    checks=None
    if diagnostic:
        assert mapping==augmapping and all(not t.requires_grad for t in target)
        grad=torch.autograd.grad(auxiliary,features[17],retain_graph=True)[0]
        actiongrad=torch.autograd.grad(augaction,features[17],retain_graph=True)[0]
        def gradients(named):
            gs=torch.autograd.grad(auxiliary,[p for _,p in named],retain_graph=True,allow_unused=True)
            return {n:float(g.float().norm()) for (n,_),g in zip(named,gs) if g is not None and g.float().norm()>0}
        heads=gradients([(n,p) for n,p in runtime.model.action_model.native.named_parameters() if p.requires_grad])
        bridges=gradients([(n,p) for n,p in runtime.model.action_model.bridge.named_parameters() if p.requires_grad])
        videos=gradients([(n,p) for n,p in runtime.e.transformer.named_parameters() if p.requires_grad and 'lora_' in n])
        assert grad.float().norm()>0 and actiongrad.float().norm()>0 and not heads and bridges and videos
        p=runtime.prepare_current(item['current'],100000+noise,1);q=runtime.prepare_current(augmented,100000+noise,1)
        assert torch.equal(p['z'][:,:,1:],q['z'][:,:,1:])
        checks=dict(routing=list(runtime.model.action_model.routing_trace),mapping=mapping,
            selected_actual_actor_memory_shapes=[list(v.shape) for v in target],
            unchanged_action_position_ids=aug_read.position_ids[0].tolist(),same_noisy_action_input_and_time=True,
            clean_target_detached=True,future_initial_noise_exact=True,auxiliary_gradient_actual_H17=float(grad.float().norm()),
            action_gradient_actual_H17=float(actiongrad.float().norm()),
            auxiliary_has_no_direct_native_action_head_gradient=True,unweighted_auxiliary_native_action_LoRA_nonzero=heads,
            unweighted_auxiliary_bridge_nonzero=bridges,unweighted_auxiliary_video_LoRA_nonzero=videos,
            weighted_auxiliary_to_action_H17_gradient_ratio=float(weight*grad.float().norm()/(.5*actiongrad.float().norm())),
            teacher='frozen C0 H17 on clean CURRENT RGB plus same initial future Gaussian; no real future',
            effective_alignment_enabled=weight>0,memory_dtype=str(memories[0].dtype),relative_MSE_dtype=str(auxiliary.dtype),augmentation=augmeta)
        del p,q,grad,actiongrad
    total.backward();del features,memories,target,total,aug_read,clean_input
    video_value=None
    if bool(item['future_valid'].all()):
        video=runtime.video_training_pass(item['current'],item['future_rgb'],110000+noise);assert torch.isfinite(video)
        video.backward();video_value=float(video.detach())
    norm=torch.nn.utils.clip_grad_norm_([p for p in runtime.model.parameters() if p.requires_grad],1);assert torch.isfinite(norm)
    if diagnostic:
        parameters=[p for n,p in runtime.e.transformer.named_parameters() if p.requires_grad and 'lora_' in n and p.grad is not None]
        checks['video_LoRA_total_gradient_norm']=float(torch.sqrt(sum(p.grad.float().square().sum() for p in parameters)))
        assert checks['video_LoRA_total_gradient_norm']>0
    optimizer.step();torch.cuda.synchronize()
    return dict(step=index+1,sample=item['key'],task_index=item['task_index'],episode_index=item['episode_index'],
        action_loss=float((clean.detach()+augaction.detach())*.5),clean_action_loss=float(clean.detach()),
        augmented_action_loss=float(augaction.detach()),alignment_loss=float(auxiliary.detach()),video_loss=video_value,
        alignment_weight=weight,grad_norm=float(norm),seconds=time.perf_counter()-started,
        peak_allocated_bytes=torch.cuda.max_memory_allocated(),diagnostics=checks,augmentation=augmeta,
        alignment_target_source='frozen_C0_H17_repeated8')


def update(runtime,data,item,index,optimizer,weight,diagnostic=False):
    if not runtime.fixed_C0_reference:
        return moving_update(runtime,data,item,index,optimizer,weight,diagnostic)
    return fixed_update(runtime,data,item,index,optimizer,weight,diagnostic)


@torch.no_grad()
def validate(runtime,data,indices):
    # Keep every common metric exactly as the donor, including OWN-clean memory
    # error. The fixed-target fit gets distinct columns instead of relabelling it.
    metrics=moving_validate(runtime,data,indices)
    if not runtime.fixed_C0_reference:return metrics
    before=rng();runtime.model.eval();samples={r['sample']:r for r in metrics['samples']};fields=[]
    try:
        for i in indices:
            item=data.get(i);fixed=current_c0_H17(runtime,item['current'],900+i);target=[fixed]*8
            current_feature,_=runtime.action_conditioning_pass(item['current'],900+i)
            current_memories=runtime.memories(current_feature,item['current'])
            row=samples[item['key']]
            row['fixed_C0_clean_memory_error']=float(memory_consistency(current_memories,target))
            del current_feature,current_memories
            for label in ['photometric','background','official_optical']:
                if label=='official_optical':augmented,_=augmented_cache().get(item,validation=True)
                else:
                    source=item['current'] if label=='photometric' else item['background_current']
                    augmented,_=augment_current(source,1900000+i)
                features,_=runtime.action_conditioning_pass(augmented,900+i)
                memories=runtime.memories(features,augmented)
                row['fixed_C0_'+label+'_memory_error']=float(memory_consistency(memories,target))
                del features,memories
            del fixed,target
    finally:restore_rng(before)
    for field in ['fixed_C0_'+label+'_memory_error' for label in ['clean','photometric','background','official_optical']]:
        metrics['mean_'+field]=float(np.mean([row[field] for row in metrics['samples']]))
    metrics['mean_training_target_memory_error']=metrics['mean_fixed_C0_official_optical_memory_error']
    metrics['teacher_target_scope']='Training: fixed C0 CURRENT+same Gaussian H17; original own-clean metrics retained separately'
    assert all(np.isfinite(v) for k,v in metrics.items() if k.startswith('mean_') and v is not None)
    return metrics
