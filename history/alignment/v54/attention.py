"""Observe actual native Q/K/V; never replace or modify attention outputs."""
from contextlib import contextmanager
import math
import torch


class NativeAttentionCapture:
    def __init__(self, attention, action_horizon=8, physical_action_offset=2):
        self.attention=attention;self.horizon=action_horizon;self.offset=physical_action_offset
        self.active=False;self.cache={};self.records=[];self.handles=[]
        self.handles.append(attention.register_forward_pre_hook(self.begin,with_kwargs=True))
        for name,module in [('q',attention.to_q),('k',attention.to_k),('v',attention.to_v)]:
            def capture(_module,_args,out,key=name):
                if self.active:self.cache[key]=out
            self.handles.append(module.register_forward_hook(capture))
        for name in ['norm_q','norm_k']:
            module=getattr(attention,name,None)
            if module is not None:
                def capture_norm(_module,_args,out,key=name):
                    if self.active:self.cache[key]=out
                self.handles.append(module.register_forward_hook(capture_norm))
        self.handles.append(attention.to_out[0].register_forward_pre_hook(self.context))

    def begin(self,module,args,kwargs):
        if not self.active:return
        self.cache={}
        assert kwargs.get('attention_mask') is None, 'Implement the actual mask before supporting masked attention'
        assert kwargs.get('encoder_hidden_states') is not None

    def context(self,module,args):
        if not self.active:return
        original=args[0];q,k,v=[self.cache[x] for x in ['q','k','v']]
        assert q.ndim==k.ndim==v.ndim==3 and k.shape==v.shape
        batch,queries,inner=q.shape;keys=k.shape[1];heads=self.attention.heads;dim=inner//heads
        assert inner==k.shape[2] and inner==heads*dim and keys==784
        prefix=queries-self.horizon;assert prefix==1 and self.horizon==8
        query=prefix+self.offset;assert query==3
        q=self.cache.get('norm_q',q.reshape(batch,queries,heads,dim).transpose(1,2))
        k=self.cache.get('norm_k',k.reshape(batch,keys,heads,dim).transpose(1,2))
        v=v.reshape(batch,keys,heads,dim).transpose(1,2)
        assert q.shape==(batch,heads,queries,dim) and k.shape==(batch,heads,keys,dim)
        assert abs(float(self.attention.scale)-dim**-.5)<1e-10
        logprob=(q.float()@k.float().transpose(-1,-2)*dim**-.5).log_softmax(-1)
        # Compare against the real native SDPA context, before its output
        # projection/dropout. Extra math reads real projected tensors only.
        with torch.no_grad():
            reconstructed=(logprob.detach().exp()@v.detach().float()).transpose(1,2).reshape(batch,queries,inner)
            difference=(reconstructed-original.detach().float()).square().mean().sqrt()
            magnitude=original.detach().float().square().mean().sqrt()
            relative=float(difference/magnitude.clamp_min(1e-8))
            assert relative<.02, ('Native attention reconstruction does not match',relative)
        # Native time,row,view,col layout: external T0 tokens are not just the
        # first196 memory positions. Do not alter state/action position IDs.
        indices=torch.arange(392,device=logprob.device).reshape(14,2,14)[:,0,:].reshape(196)
        external=logprob[:,:,query,:].index_select(-1,indices)
        log_mean=torch.logsumexp(external,dim=1)-math.log(heads)
        log_mass=torch.logsumexp(log_mean,dim=-1,keepdim=True)
        conditional=log_mean-log_mass
        assert torch.allclose(conditional.exp().sum(-1),torch.ones(batch,device=q.device),atol=2e-5,rtol=0)
        self.records.append(dict(log_probability=conditional,state_prefix_tokens=prefix,query_index=query,
            action_offset=self.offset,queries=queries,keys=keys,heads=heads,batch=batch,
            context_reconstruction_relative_RMS=relative,
            current_external_mass=log_mass.detach().exp().flatten().cpu().tolist()))

    @contextmanager
    def observe(self):
        assert not self.active and not self.records
        self.active=True;self.cache={}
        try:yield self
        finally:self.active=False;self.cache={}

    def take(self):
        assert len(self.records)==1
        return self.records.pop()

    def close(self):
        assert not self.active
        for handle in self.handles:handle.remove()
        self.handles=[];self.cache={};self.records=[]


def teacher_motion(target):
    assert target.shape==(1,784,768) and not target.requires_grad
    groups=target.reshape(1,2,14,2,14,768).permute(0,1,3,2,4,5).reshape(1,2,2,196,768)
    score=(groups[:,1,0]-groups[:,0,0]).float().norm(dim=-1)
    assert score.shape==(1,196)
    valid=bool(float(score.sum())>1e-8)
    return (score+1e-12)/(score.sum(-1,keepdim=True)+196e-12),valid


def KL(log_probability,target):
    assert log_probability.ndim==2 and log_probability.shape[-1]==196 and target.shape==(1,196)
    target=target.detach().float()
    return (target*(target.log()-log_probability)).sum(-1).mean()
