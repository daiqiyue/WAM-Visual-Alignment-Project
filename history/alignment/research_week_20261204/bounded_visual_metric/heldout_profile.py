"""Evaluate the direction of the proposed clean relational loss on fixed action memory."""
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .measure import HERE,N,PRIOR,examples,read,save_csv,sha
from .objective import RelationalAlignment,profiles


def main():
    source=read(PRIOR/'plan.json')
    windows=read(source['windows'])['samples']
    task=np.array([s['spec']['task_index'] for s in windows])
    ep=np.array([s['spec']['episode_index'] for s in windows])
    phase=np.array([w['phase']*(1 if i<N else 2) for i,w in enumerate(windows)])
    actions,_=examples(source,windows,ep,task,phase)
    metric=RelationalAlignment('cpu')
    torch.set_num_threads(4)
    out=HERE/('heldout_CPU_'+os.environ['SLURM_JOB_ID']);out.mkdir()
    rows=[]
    with np.load(source['features']) as a:
        teacher=torch.from_numpy(a['teacher_mean'][N:])
        native=torch.from_numpy(a['native_mean'][N:].transpose(0,2,1,3,4).copy()).float()
    for i in range(len(teacher)):
        j=N+i;t=int(task[j]);eid=int(ep[j])
        bank=np.where(metric.tasks==t)[0]
        assert eid not in metric.episodes[bank]
        take=torch.as_tensor(bank)
        z=metric.student.encode(native[i:i+1],t).detach().requires_grad_()
        anchors=metric.student.raw_bank[take]
        with torch.no_grad():
            tv=metric.teacher.encode(teacher[i:i+1],t)
            teacher_raw=profiles(tv,metric.teacher.raw_bank[take])
            bounded=profiles(metric.teacher.bounded(tv),metric.teacher.bounded_bank[take])
            true_native=profiles(metric.student.bounded(z),metric.student.bounded_bank[take])
            perm=np.arange(len(bank))
            for stage in range(3):
                group=np.flatnonzero(metric.phases[bank]==stage)
                order=np.random.default_rng(4991+t*3+stage).permutation(group);perm[order]=np.roll(order,1)
            targets={'raw_teacher':teacher_raw,'bounded_teacher':bounded,
                     'shuffled_anchor':bounded[torch.as_tensor(perm)],'bounded_native_initialization':true_native}
        before=profiles(z,anchors)
        pooled=native[i:i+1].detach().requires_grad_()
        reference,n=metric(pooled,teacher[i:i+1],t,eid)
        assert n==len(bank)
        def action_cost(nearest):
            return float(np.abs(actions[j]-actions[bank[nearest]]).mean())
        base_near=int(before.argmin().item())
        dist=torch.linalg.vector_norm(anchors-z.detach(),dim=1)
        step=.1*float(dist.median())
        for name,target in targets.items():
            loss=1-torch.dot(before,target)
            np.testing.assert_allclose(loss.detach(),reference[name].detach(),rtol=1e-4,atol=2e-6)
            grad=torch.autograd.grad(loss,z,retain_graph=True)[0]
            unit=grad.detach()/grad.detach().norm()
            assert torch.isfinite(unit).all()
            with torch.no_grad():
                candidate=z.detach()-step*unit
                after=profiles(candidate,anchors)
                after_near=int(after.argmin())
                after_loss=float(1-after@target)
            rows.append(dict(task=t,episode=eid,frame=windows[j]['spec']['frame'],method=name,before_MAE=action_cost(base_near),
                after_MAE=action_cost(after_near),target_neighbor_MAE=action_cost(int(target.argmin())),old_neighbor=int(ep[bank[base_near]]),
                new_neighbor=int(ep[bank[after_near]]),changed=int(after_near!=base_near),
                loss_before=float(loss.detach()),loss_after=after_loss,step=step,gradient_norm=float(grad.norm())))
    save_csv(out/'queries.csv',rows)
    summary={}
    for method in sorted(targets):
        sub=[r for r in rows if r['method']==method]
        assert len(sub)==142 and len({r['episode'] for r in sub})==71
        summary[method]={k:float(np.mean([r[k] for r in sub])) for k in ['before_MAE','after_MAE','target_neighbor_MAE','loss_before','loss_after']}
        summary[method]['changed']=sum(r['changed'] for r in sub)
        summary[method]['lower_loss']=sum(r['loss_after']<r['loss_before'] for r in sub)
    assert abs(summary['bounded_teacher']['before_MAE']-.11628397058328273)<1e-7
    assert abs(summary['bounded_teacher']['target_neighbor_MAE']-.13567617205037197)<1e-7
    (out/'completed.json').write_text(json.dumps(dict(plan=sha(HERE/'heldout_plan.md'),code=sha(__file__),
        rows_sha256=sha(out/'queries.csv'),summary=summary,new_policy_updates=0,rollouts_added=0),indent=2))
    print(summary)


if __name__=='__main__':main()
