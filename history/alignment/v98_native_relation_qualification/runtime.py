"""Change only the training target; original actor input and sampler remain intact."""
import torch
from v7.runtime import WarmRuntime
from v67_arps.teacher import Teacher
from v6.checkpoint import rng
from v34.verify_training import same_values
from v33.common import write
from v97_temporal_correspondence.objective import temporal_loss


class Runtime(WarmRuntime):
    def __init__(self,out,arm,seed=0,inference=False):
        assert arm in ['none','current','future']
        super().__init__(out,'warm_baseline',seed,inference=True)
        self.arm=arm
        self.initialization.update(relation_arm=arm,
            relation_source='v97 fixed crop-aware H17 cross-time relations, bidirectionalKL temperature0.1',
            actor_interface='Original784memory; nativeDiT + QVLoRA and original8residual bridges',
            teacher_in_actor_input=False,online_teacher=False,new_action_parameters=False)
        self.teacher=None
        if arm!='none' and not inference:
            before=rng();self.teacher=Teacher();assert same_values(before,rng())
        write(out/'initialization.json',self.initialization)

    def auxiliary(self,features,targets):
        if self.arm=='none':return features[17].float().sum()*0
        current,future,valid,_=targets
        target=current if self.arm=='current' else future[:,0]
        return temporal_loss(features[17],current,target,valid[:,0])


def optimizer(runtime):
    params=[p for p in runtime.model.parameters() if p.requires_grad]
    assert params and all(p.dtype==torch.float32 for p in params)
    return torch.optim.AdamW(params,lr=1e-5,betas=(.9,.95),weight_decay=1e-8)


def update(rt,data,index,opt,weight,diagnostic=False):
    item=data.get(index);rt.train_mode();opt.zero_grad(set_to_none=True)
    before=rng();targets=rt.teacher.targets(item,data) if rt.teacher is not None else None
    assert same_values(before,rng())
    features,mapping=rt.action_conditioning_pass(item['current'],100000+index)
    memories=rt.memories(features,item['current'])
    torch.manual_seed(500000+index);torch.cuda.manual_seed_all(500000+index)
    action=rt.action_loss(memories,item);aux=rt.auxiliary(features,targets)
    assert torch.isfinite(action) and torch.isfinite(aux)
    evidence=None
    if diagnostic:
        a=torch.autograd.grad(action,[features[17]],retain_graph=True)[0]
        evidence=dict(action_to_native_H17=float(a.float().norm()),GT_future_in_actor=mapping['GT_future_in_condition'])
        assert evidence['action_to_native_H17']>0 and not evidence['GT_future_in_actor']
        if rt.arm!='none':
            values=torch.autograd.grad(aux,[p for p in rt.e.transformer.parameters() if p.requires_grad],retain_graph=True,allow_unused=True)
            evidence['auxiliary_to_video_LoRA']=sum(float(v.float().square().sum()) for v in values if v is not None)**.5
            assert evidence['auxiliary_to_video_LoRA']>0
            del values
        del a
    (action+weight*aux).backward();del features,memories,targets
    video_value=None
    if bool(item['future_valid'].all()):
        video=rt.video_training_pass(item['current'],item['future_rgb'],110000+index)
        assert torch.isfinite(video);video.backward();video_value=float(video.detach())
    norm=torch.nn.utils.clip_grad_norm_([p for p in rt.model.parameters() if p.requires_grad],1.)
    assert torch.isfinite(norm);opt.step()
    return dict(step=index+1,sample=item['key'],action_loss=float(action.detach()),auxiliary_KL=float(aux.detach()),
        video_loss=video_value,gradient_norm=float(norm),weight=weight,diagnostics=evidence)
