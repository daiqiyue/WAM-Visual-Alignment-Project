"""Identical action/video objectives; none/current/future change only representation targets."""
import time
import torch
from v6.checkpoint import rng,restore_rng
from v34.verify_training import same_values

def update(runtime,data,item,index,opt,weight,diagnostic=False):
    started=time.perf_counter();torch.cuda.reset_peak_memory_stats();runtime.train_mode();opt.zero_grad(set_to_none=True)
    before=rng();targets=runtime.teacher.targets(item,data) if runtime.teacher is not None else None
    assert same_values(before,rng())
    features,mapping=runtime.action_conditioning_pass(item['current'],100000+index)
    torch.manual_seed(500000+index);torch.cuda.manual_seed_all(500000+index)
    action,states=runtime.action_loss(features,item);rep,details=runtime.representation_loss(states,targets)
    total=action+weight*rep;assert torch.isfinite(total)
    checks=None
    if diagnostic:
        def norm(loss,parameters):
            g=torch.autograd.grad(loss,parameters,retain_graph=True,allow_unused=True)
            values=[v.float().square().sum() for v in g if v is not None]
            return float(torch.stack(values).sum().sqrt()) if values else 0.
        action_grad={str(k):norm(action,[features[k]]) for k in runtime.required_layers}
        rep_grad={str(k):norm(rep,[features[k]]) for k in runtime.required_layers}
        video=[p for p in runtime.e.transformer.parameters() if p.requires_grad]
        checks=dict(action_to_selected_layers=action_grad,representation_to_selected_layers=rep_grad,
            action_to_state_predictor=norm(action,list(runtime.model.action_model.predictor.parameters())),
            representation_to_video_LoRA=norm(rep,video),routing=list(runtime.model.action_model.routing_trace),
            mapping=mapping,teacher_RNG_unchanged=True,innovation_weight=0)
        assert all(v>0 for v in action_grad.values()) and checks['action_to_state_predictor']>0
        if runtime.arm!='none':assert any(v>0 for v in rep_grad.values()) and checks['representation_to_video_LoRA']>0
    total.backward();del features,states,total,targets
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
    saved=rng();runtime.model.eval();rows=[]
    try:
        for index in indices:
            item=data.get(index);features,_=runtime.action_conditioning_pass(item['current'],900+index)
            torch.manual_seed(900+index);torch.cuda.manual_seed_all(900+index)
            action,states=runtime.action_loss(features,item)
            targets=runtime.teacher.targets(item,data) if runtime.teacher is not None else None
            rep,details=runtime.representation_loss(states,targets)
            rows.append(dict(sample=item['key'],task_index=item['task_index'],action_loss=float(action),representation_loss=float(rep),**{k:v for k,v in details.items() if k!='target_metadata'}))
    finally:restore_rng(saved)
    return dict(samples=rows,windows=len(rows),episodes=len({r['sample'].split(':')[0] for r in rows}),
        mean_action_loss=sum(r['action_loss'] for r in rows)/len(rows),mean_representation_loss=sum(r['representation_loss'] for r in rows)/len(rows))
