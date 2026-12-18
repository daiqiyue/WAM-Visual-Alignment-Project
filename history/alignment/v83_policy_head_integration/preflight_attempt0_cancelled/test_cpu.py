"""Checkpoint mismatch rejection using a CPU-only fixture, no optimizer step."""
import copy
import json
from pathlib import Path
from types import SimpleNamespace
import torch
from v33.common import ROOT, write, now, sha, digest
from v34.verify_training import same_values
from v6.checkpoint import rng
from .checkpoint import payload, restore

BASE=ROOT/'alignment/v83_policy_head_integration'

def main():
    p=json.loads((BASE/'plan.json').read_text())
    assert digest({k:v for k,v in p.items() if k!='identity_sha256'})==p['identity_sha256']
    for name,expected in p['sources'].items():assert sha(ROOT/name)==expected,name
    torch.set_num_threads(2)
    model=torch.nn.Sequential(torch.nn.Linear(3,4),torch.nn.Linear(4,2)).float()
    runtime=SimpleNamespace(model=model,initialization=dict(interface='native784_residual8',scope='full',seed=0))
    opt=torch.optim.AdamW(model.parameters(),lr=1e-5,betas=(.9,.95),weight_decay=1e-8)
    state=payload(runtime,opt,step=0,coverage={'updates':0})
    original={n:p.detach().clone() for n,p in model.named_parameters()}
    with torch.no_grad():
        for param in model.parameters():param.add_(.125)
    step,coverage=restore(state,runtime,opt)
    assert step==0 and coverage=={'updates':0}
    assert all(torch.equal(original[n],v) for n,v in model.named_parameters())
    assert same_values(rng(),state['rng']) and not opt.state
    def reject(name,mutate):
        bad=copy.deepcopy(state);mutate(bad)
        before={n:p.detach().clone() for n,p in model.named_parameters()}
        try:restore(bad,runtime,opt)
        except ValueError:pass
        else:raise AssertionError('Did not reject '+name)
        assert all(torch.equal(before[n],v) for n,v in model.named_parameters())
        return name
    first=next(iter(state['parameters']))
    checks=[]
    checks.append(reject('interface',lambda s:s['initialization'].update(interface='learned32')))
    checks.append(reject('source',lambda s:s['sources'].update({'fake.py':'bad'})))
    checks.append(reject('optimizer_order',lambda s:s['optimizer_parameter_names'][0].reverse()))
    checks.append(reject('dtype',lambda s:s['parameters'].update({first:s['parameters'][first].double()})))
    checks.append(reject('nonfinite',lambda s:s['parameters'][first].fill_(float('nan'))))
    checks.append(reject('missing_parameter',lambda s:s['parameters'].pop(first)))
    write(BASE/'CPU_completed.json',dict(status='completed_CPU_fixture',utc=now(),plan_sha256=p['identity_sha256'],
        exact_restore_after_fixture_parameter_corruption=True,strict_rejections=checks,optimizer_state='empty_step0_only',
        optimizer_updates=0,new_rollouts=0,actual_policy_forward_tested=False))
    print('CPU checkpoint contract fixture passed',flush=True)

if __name__=='__main__':main()
