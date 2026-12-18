"""Run the directional objective on the already locked clean C0 archive."""

from pathlib import Path
from statistics import median

import numpy as np
import torch

from v33.common import digest, now, sha, write
from v506_paired_visual_readout.archive_readout import ARCHIVE, read, relation
from v509_joint_target_specificity.check import LOCK as PRIOR_PLAN, VIEWS

from .decompose import HERE, LOCK
from .objective import distance_rings, temporal_direction_loss


def contracts():
    gen = torch.Generator().manual_seed(510)
    earlier = torch.randn((1,64,64),generator=gen,requires_grad=True)
    later = torch.randn((1,64,64),generator=gen,requires_grad=True)
    student = later-earlier
    target = (student.detach()+.1*torch.randn(student.shape,generator=gen)).requires_grad_()
    rings = distance_rings(student.device)
    bias = (rings*torch.linspace(-1,1,8)[:,None,None]).sum(0)
    good = temporal_direction_loss(student,target)
    torch.testing.assert_close(temporal_direction_loss(student+bias,target-bias),good,rtol=1e-5,atol=1e-6)
    assert temporal_direction_loss(-student,target)>good
    e,l,t = torch.autograd.grad(good,(earlier,later,target),allow_unused=True)
    assert t is None and all(torch.isfinite(g).all() and g.norm()>0 for g in (e,l))
    torch.testing.assert_close(e,-l,rtol=0,atol=0)


def main():
    torch.set_num_threads(1)
    contracts()
    plan,source = read(LOCK),read(PRIOR_PLAN)
    assert plan['identity_sha256']==digest({k:v for k,v in plan.items() if k!='identity_sha256'})
    assert all(sha(path)==h for path,h in (plan['sources']|source['sources']).items())
    proof = read(ARCHIVE)
    assert sha(proof['GPU_result'])==proof['GPU_result_sha256']
    index = {r['index']:r for r in read(proof['GPU_result'])['samples'] if r['split']=='validation'}
    rows = []
    for pair in plan['samples']:
        operands = []
        for window in pair:
            r = index[window]
            assert sha(r['relation_file'])==r['relation_sha256']
            with np.load(r['relation_file'],allow_pickle=False) as d:
                k,v,t = (np.asarray(d[name],dtype=np.float64) for name in ('k_repeat','v_repeat','teacher_repeat'))
                targets = [relation(t[0,i],t[0,i]) for i in range(2)]
                students = [[relation(k[j,0,i],v[j,0,i]) for i in range(2)] for j in plan['readers']]
            operands.append((torch.tensor(np.asarray(students)),torch.tensor(np.asarray(targets))))
        early,late = operands
        student,target = (b-a for a,b in zip(early,late,strict=True))
        for i,view in enumerate(VIEWS):
            teacher = target[i].expand_as(student[:,i])
            correct = float(temporal_direction_loss(student[:,i],teacher))
            swapped = float(temporal_direction_loss(-student[:,i],teacher))
            blank = float(temporal_direction_loss(torch.zeros_like(student[:,i]),teacher))
            rows.append(dict(windows=pair,view=view,correct=correct,swapped=swapped,zero_change=blank))
    summary = {}
    for view in VIEWS:
        selected = [r for r in rows if r['view']==view]
        summary[view] = {key:dict(n=len(selected),correct_better=sum(r['correct']<r[key] for r in selected),
                                  median_delta=median(r[key]-r['correct'] for r in selected))
                         for key in ('swapped','zero_change')}
    result = HERE/'objective_verified.json'
    assert not result.exists()
    write(result,dict(plan=str(LOCK),sources={str(p):sha(p) for p in (LOCK,Path(__file__),HERE/'objective.py')},
                      contracts_passed=True,rows=rows,summary=summary,clean_episodes=10,
                      optimizer_updates=0,new_rollouts=0,plus_inputs=0,utc=now()))
    print(summary,flush=True)


if __name__=='__main__':
    main()
