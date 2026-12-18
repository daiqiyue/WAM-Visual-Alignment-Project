import time
import torch
from v6.checkpoint import rng,restore_rng
from v34.verify_training import same_values

def gradnorm(loss,parameters):
    grads=torch.autograd.grad(loss,parameters,allow_unused=True,retain_graph=True)
    values=[v.float().square().sum() for v in grads if v is not None]
    return float(torch.stack(values).sum().sqrt()) if values else 0.

def update(runtime,data,item,index,opt,weight,diagnostic=False):
    started=time.perf_counter();runtime.train_mode();opt.zero_grad(set_to_none=True)
    before=rng();targets=runtime.teacher.targets(item,data) if runtime.teacher else None
    assert same_values(before,rng())
    features,mapping=runtime.action_conditioning_pass(item['current'],100000+index)
    torch.manual_seed(500000+index);torch.cuda.manual_seed_all(500000+index)
    action,rep,details,memories=runtime.action_and_representation(features,item,targets)
    checks=None
    if diagnostic:
        checks=dict(routing=list(runtime.model.action_model.routing_trace),
            memory_shapes=[list(m.shape) for m in memories],teacher_RNG_unchanged=True,
            action_to_each_memory=[gradnorm(action,[m]) for m in memories],mapping=mapping)
        assert checks['routing']==list(range(8))
        assert all(v>0 for v in checks['action_to_each_memory'])
        if runtime.arm!='none':
            video=[p for p in runtime.e.transformer.parameters() if p.requires_grad]
            checks.update(alignment_to_each_memory=[gradnorm(rep,[m]) for m in memories],
                alignment_to_video_LoRA=gradnorm(rep,video))
            assert all(v>0 for v in checks['alignment_to_each_memory']) and checks['alignment_to_video_LoRA']>0
        assert not any(p.requires_grad for p in runtime.model.anchor_readout.parameters())
    total=action+weight*rep;assert torch.isfinite(total);total.backward()
    del features,memories,total,targets
    video_value=None
    if bool(item['future_valid'].all()):
        video=runtime.video_training_pass(item['current'],item['future_rgb'],110000+index)
        assert torch.isfinite(video);video.backward();video_value=float(video.detach())
    norm=torch.nn.utils.clip_grad_norm_([p for p in runtime.model.parameters() if p.requires_grad],1.)
    assert torch.isfinite(norm);opt.step();torch.cuda.synchronize()
    return dict(step=index+1,sample=item['key'],episode_index=item['episode_index'],task_index=item['task_index'],
        action_loss=float(action.detach()),representation_loss=float(rep.detach()),video_loss=video_value,
        alignment_weight=weight,grad_norm=float(norm),teacher_readouts=details,diagnostics=checks,
        seconds=time.perf_counter()-started,peak_allocated_bytes=torch.cuda.max_memory_allocated(),innovation_weight=0)

@torch.no_grad()
def validate(runtime,data,indices):
    before=rng();runtime.model.eval();rows=[]
    try:
        for i in indices:
            item=data.get(i);features,_=runtime.action_conditioning_pass(item['current'],900+i)
            torch.manual_seed(900+i);torch.cuda.manual_seed_all(900+i)
            targets=runtime.teacher.targets(item,data) if runtime.teacher else None
            action,rep,details,_=runtime.action_and_representation(features,item,targets)
            rows.append(dict(sample=item['key'],action_loss=float(action),representation_loss=float(rep),**details))
    finally:restore_rng(before)
    return dict(samples=rows,windows=len(rows),episodes=len({r['sample'].split(':')[0] for r in rows}),
        mean_action_loss=sum(r['action_loss'] for r in rows)/len(rows),
        mean_representation_loss=sum(r['representation_loss'] for r in rows)/len(rows))

