"""Frozen-input gradient, optimizer filtering, and one-group resume fixture."""
import io,json
from types import SimpleNamespace
import torch
from torch import nn
from v33.common import write,now
from v34.verify_training import same_values
from v84_head_fit.checkpoint import payload,load,cpu_copy
from .core import BASE,plan,configure_optimizer,named_digest


def fixture(condition):
    torch.manual_seed(0)
    model=nn.Module();model.video=nn.Linear(3,3);model.action_model=nn.Module()
    model.action_model.predictor=nn.Linear(3,3);model.action_model.native=nn.Linear(3,2)
    groups=[dict(name='native_head',params=list(model.action_model.native.parameters()),lr=1e-5),
            dict(name='state_and_supervision',params=list(model.action_model.predictor.parameters()),lr=1e-4),
            dict(name='video_LoRA',params=list(model.video.parameters()),lr=1e-5)]
    rt=SimpleNamespace(model=model,initialization={'condition':condition,'optimizer_groups':[{'name':g['name'],'lr':g['lr']} for g in groups]})
    opt=torch.optim.AdamW(groups,betas=(.9,.95),weight_decay=1e-8)
    opt,nonhead,report=configure_optimizer(rt,opt,condition)
    return rt,opt,nonhead


def update(rt,opt):
    rt.model.train();opt.zero_grad(set_to_none=True)
    visual=rt.model.video(torch.ones(1,3));memory=rt.model.action_model.predictor(visual)
    loss=rt.model.action_model.native(memory).square().sum();loss.backward()
    video=visual.square().mean()
    if video.requires_grad:
        # Recompute this independent branch, matching production's sequential
        # action and video graphs rather than reusing a freed graph.
        rt.model.video(torch.ones(1,3)).square().mean().backward()
    opt.step()
    return bool(video.requires_grad)


def main():
    p=plan();torch.set_num_threads(2);rows=[]
    from v34 import safe_storage
    safe_storage.BASE=BASE;capacity=safe_storage.storage_check(p['global_growth_reservation_bytes'])
    for condition in p['conditions']:
        rt,opt,nonhead=fixture(condition);start=named_digest(nonhead)
        backprop=update(rt,opt);after=named_digest(nonhead);fixed=condition!='joint_reference'
        assert (start==after)==fixed and backprop==(not fixed)
        if fixed:
            assert all(q.grad is None and not q.requires_grad for q in nonhead.values())
            assert len(opt.param_groups)==1 and opt.param_groups[0]['lr']==1e-5
        state=payload(rt,opt,1,{'updates':1},p,True);stream=io.BytesIO();torch.save(state,stream)
        update(rt,opt);expected={n:q.detach().clone() for n,q in rt.model.named_parameters()};expected_opt=cpu_copy(opt.state_dict())
        fresh,newopt,_=fixture(condition);stream.seek(0);load(stream,fresh,p,newopt);update(fresh,newopt)
        assert all(torch.equal(expected[n],q) for n,q in fresh.model.named_parameters())
        assert same_values(expected_opt,cpu_copy(newopt.state_dict()))
        rows.append(dict(condition=condition,frozen_nonhead_exact=fixed,video_grad_branch=backprop,nonzero_optimizer_fixture_replay_exact=True))
    write(BASE/'CPU_preflight.json',dict(status='completed_CPU_preflight',utc=now(),plan_sha256=p['identity_sha256'],
          conditions=rows,capacity=capacity,actual_policy_updates_executed=0,new_rollouts=0))
    print('Fixed-input gradient and one-group optimizer resume fixture passed',flush=True)

if __name__=='__main__':main()
