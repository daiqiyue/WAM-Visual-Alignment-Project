"""Clean-only relation supervision on the native fourth-step wrist input."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

def slots(device):
    layout=torch.arange(784,device=device).reshape(2,14,2,14)
    return layout[0,:,1,:].reshape(-1)

class WristAdapter(nn.Module):
    def __init__(self):
        super().__init__()
        self.down=nn.Linear(2048,16,bias=False)
        self.up=nn.Linear(16,2048,bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self,memories):
        ids=slots(memories[0].device)
        field=torch.cat([m.index_select(1,ids) for m in memories],0)
        with torch.autocast('cuda',enabled=False):
            raw=field.float()
            residual=self.up(F.silu(self.down(F.layer_norm(raw,(2048,)))))
            corrected=(raw+residual*raw.square().mean(-1,keepdim=True).clamp_min(1e-8).sqrt()).to(field.dtype)
        fixed=[m.index_copy(1,ids,row[None]) for m,row in zip(memories,corrected,strict=True)]
        return fixed,corrected

def log_rel(field):
    with torch.autocast('cuda',enabled=False):
        x=field.float()
        x=F.normalize(x-x.mean(dim=1,keepdim=True),dim=-1)
        logits=x@x.transpose(1,2)/.1
        logits=logits.masked_fill(torch.eye(196,device=x.device,dtype=torch.bool)[None],-10000)
        return logits.log_softmax(-1)

@torch.no_grad()
def target(teacher,obs):
    rgb=torch.from_numpy(np.ascontiguousarray(obs.wrist_image)).cuda().float().permute(2,0,1)[None]/255
    x=F.interpolate(rgb,(448,448),mode='bilinear',align_corners=False)
    x=(x-x.new_tensor([.485,.456,.406])[None,:,None,None])/x.new_tensor([.229,.224,.225])[None,:,None,None]
    hidden=teacher(pixel_values=x).last_hidden_state[:,1+teacher.config.num_register_tokens:]
    assert hidden.shape==(1,1024,768)
    patches=F.adaptive_avg_pool2d(hidden.transpose(1,2).reshape(1,768,32,32),(14,14)).flatten(2).transpose(1,2)
    return log_rel(patches)

def align(field,teacher_logp):
    return (teacher_logp.exp()*(teacher_logp-log_rel(field))).sum(-1).mean()

def control(pred,expert):
    err=(pred.float()[0,:,:7]-expert).square().mean(0)
    return (err[:3].mean()+err[3:6].mean()+err[6])/3

@torch.no_grad()
def sample(rt,mem,obs,seed,adapter=None,want_capture=False):
    head=rt.model.action_model;n=head.native;cache={};schedule=[]
    assert len(mem)==8 and n.num_inference_timesteps==4
    state=np.stack([np.sin(obs.proprio),np.cos(obs.proprio)],axis=-1).reshape(1,1,-1)
    def action_input(module,args):
        if want_capture and len(schedule)==3:cache['x']=args[0].detach()
    def step(module,args,kwargs):
        k=len(schedule);t=int(kwargs['timestep'].item())
        assert t==int((1-k/4)*n.num_timestep_buckets)
        schedule.append(t)
        if k==3:
            if want_capture:cache.update(hidden=kwargs['hidden_states'].detach(),time=kwargs['timestep'].detach())
            if adapter is not None:
                fixed,_=adapter(mem);head._memories=fixed;kwargs['encoder_hidden_states']=fixed[0]
        return args,kwargs
    ha=n.action_encoder.register_forward_pre_hook(action_input)
    hb=n.model.register_forward_pre_hook(step,with_kwargs=True)
    try:
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.manual_seed(seed+1);torch.cuda.manual_seed_all(seed+1)
            with torch.autocast('cuda',dtype=torch.bfloat16),head.routed(mem):
                raw=n.predict_action(mem[0],torch.from_numpy(state).cuda().to(n.dtype))
        assert len(schedule)==4 and head.routing_trace==list(range(8))*4
        return raw,cache
    finally:ha.remove();hb.remove()

def replay(rt,mem,cache,adapter):
    head=rt.model.action_model;n=head.native
    fixed,field=adapter(mem)
    with torch.autocast('cuda',dtype=torch.bfloat16),head.routed(fixed):
        output=n.model(hidden_states=cache['hidden'],encoder_hidden_states=fixed[0],timestep=cache['time'])
        vel=n.action_decoder(output)[:,-n.action_horizon:]
        pred=cache['x']-.25*vel
    assert head.routing_trace==list(range(8))
    return pred,field
