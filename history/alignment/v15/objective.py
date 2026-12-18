"""v15 missing factorial cell: native photometric pairing plus existing readout loss."""
import time
import numpy as np
import torch
from v6.checkpoint import rng,restore_rng
from v8.augmentation import augment_current
from v8.train import set_action_noise
from v12.readout import capture,consistency,same_action_noise

MODES=('native_photometric_readout',)


def augmented_current(runtime,item,seed):
    assert runtime.mode in MODES
    source=item['current'] if runtime.mode==MODES[0] else item['background_current']
    result,metadata=augment_current(source,seed)
    metadata.update(background_texture=runtime.mode!=MODES[0],same_physical_state=True,
                    texture_seed_key=item['key'],RGB_source='actual native environment',uses_future=False)
    assert np.array_equal(result.proprio,item['current'].proprio) and result.instruction==item['current'].instruction
    return result,metadata


def update(runtime,data,item,index,optimizer,weight,diagnostic=False):
    assert runtime.mode in MODES and weight==.1
    started=time.perf_counter();torch.cuda.reset_peak_memory_stats();runtime.train_mode();optimizer.zero_grad(set_to_none=True)
    noise=index+runtime.seed*1000000
    augmented,augmeta=augmented_current(runtime,item,1200000+noise)
    features,mapping=runtime.action_conditioning_pass(item['current'],100000+noise);memories=runtime.memories(features,item['current'])
    set_action_noise(noise)
    with capture(runtime.model.action_model.native) as clean_read:clean=runtime.action_loss(memories,item)
    target=[v.detach() for v in clean_read.values];clean_input=clean_read.action_inputs[0];full_shapes=clean_read.full_shapes
    del clean_read
    (.5*clean).backward();del features,memories
    features,augmapping=runtime.action_conditioning_pass(augmented,100000+noise);memories=runtime.memories(features,augmented)
    set_action_noise(noise)
    with capture(runtime.model.action_model.native) as aug_read:augaction=runtime.action_loss(memories,item)
    assert same_action_noise(clean_input,aug_read.action_inputs[0])
    auxiliary=consistency(aug_read.values,target);total=.5*augaction+weight*auxiliary
    assert torch.isfinite(total) and torch.isfinite(clean)
    checks=None
    if diagnostic:
        assert mapping==augmapping and all(not t.requires_grad for t in target)
        grad=torch.autograd.grad(auxiliary,features[17],retain_graph=True)[0]
        actiongrad=torch.autograd.grad(augaction,features[17],retain_graph=True)[0]
        named=[(n,p) for n,p in runtime.model.action_model.native.named_parameters() if p.requires_grad]
        head_grads=torch.autograd.grad(auxiliary,[p for _,p in named],retain_graph=True,allow_unused=True)
        nonzero={n:float(g.float().norm()) for (n,_),g in zip(named,head_grads) if g is not None and g.norm()>0}
        video_named=[(n,p) for n,p in runtime.e.transformer.named_parameters() if p.requires_grad and 'lora_' in n]
        video_grads=torch.autograd.grad(auxiliary,[p for _,p in video_named],retain_graph=True,allow_unused=True)
        video_nonzero={n:float(g.float().norm()) for (n,_),g in zip(video_named,video_grads) if g is not None and g.norm()>0}
        assert grad.norm()>0 and actiongrad.norm()>0 and nonzero and video_nonzero
        p=runtime.prepare_current(item['current'],100000+noise,1);q=runtime.prepare_current(augmented,100000+noise,1)
        assert torch.equal(p['z'][:,:,1:],q['z'][:,:,1:])
        checks=dict(routing=list(runtime.model.action_model.routing_trace),mapping=mapping,full_attention_output_shapes=full_shapes,
                    selected_action_readout_shapes=[list(v.shape) for v in target],cross_block_ids=aug_read.blocks,
                    unchanged_action_position_ids=aug_read.position_ids[0].tolist(),same_noisy_action_input_and_time=True,
                    clean_target_detached=True,future_initial_noise_exact=True,auxiliary_gradient_actual_H17=float(grad.float().norm()),
                    action_gradient_actual_H17=float(actiongrad.float().norm()),unweighted_auxiliary_native_action_LoRA_nonzero=nonzero,
                    unweighted_auxiliary_video_LoRA_nonzero=video_nonzero,
                    weighted_auxiliary_to_action_H17_gradient_ratio=float(weight*grad.float().norm()/(.5*actiongrad.float().norm())),
                    teacher='moving stop-gradient clean student visual reads; no external teacher',
                    effective_alignment_enabled=weight>0,augmentation=augmeta)
        del p,q,grad,actiongrad,head_grads,video_grads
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
                peak_allocated_bytes=torch.cuda.max_memory_allocated(),diagnostics=checks,augmentation=augmeta)


@torch.no_grad()
def validate(runtime,data,indices):
    before=rng();runtime.model.eval();rows=[]
    try:
        for i in indices:
            item=data.get(i);features,_=runtime.action_conditioning_pass(item['current'],900+i);memories=runtime.memories(features,item['current'])
            torch.manual_seed(900+i);torch.cuda.manual_seed_all(900+i)
            with capture(runtime.model.action_model.native) as clean_read:clean=float(runtime.action_loss(memories,item))
            target=[v.detach() for v in clean_read.values];row=dict(sample=item['key'],task_index=item['task_index'],action_loss=clean)
            for label,source in [('photometric',item['current']),('background',item['background_current'])]:
                augmented,metadata=augment_current(source,1900000+i)
                features,_=runtime.action_conditioning_pass(augmented,900+i);memories=runtime.memories(features,augmented)
                torch.manual_seed(900+i);torch.cuda.manual_seed_all(900+i)
                with capture(runtime.model.action_model.native) as captured:loss=float(runtime.action_loss(memories,item))
                assert same_action_noise(clean_read.action_inputs[0],captured.action_inputs[0])
                row[label+'_action_loss']=loss;row[label+'_readout_error']=float(consistency(captured.values,target))
            trained_branch='photometric' if runtime.mode==MODES[0] else 'background'
            row['augmented_action_loss']=row[trained_branch+'_action_loss'];row['alignment_loss']=row[trained_branch+'_readout_error']
            row['video_loss']=float(runtime.video_training_pass(item['current'],item['future_rgb'],1190900+i)) if bool(item['future_valid'].all()) else None
            rows.append(row)
    finally:restore_rng(before)
    fields=['action_loss','augmented_action_loss','alignment_loss','photometric_action_loss','background_action_loss','photometric_readout_error','background_readout_error']
    metrics={'mean_'+k:float(np.mean([r[k] for r in rows])) for k in fields}
    videos=[r['video_loss'] for r in rows if r['video_loss'] is not None]
    metrics.update(mean_video_loss=float(np.mean(videos)) if videos else None,video_loss_windows=len(videos),windows=len(rows),
                   episodes=len({r['sample'].split(':')[0] for r in rows}),samples=rows,
                   teacher_target_scope='Each model own moving clean-student readout; not a fixed external representation target',
                   augmented_loss_comparison='Use the common photometric/background metrics across arms; training-branch augmented loss differs by arm')
    assert all(np.isfinite(v) for k,v in metrics.items() if k.startswith('mean_') and v is not None)
    return metrics
