"""Remove the clean task's query-independent anchor profile, before normalizing."""
from pathlib import Path
import os
import json

import numpy as np
import torch
import torch.nn.functional as F

from research_week_20261204.bounded_visual_metric.measure import N,PRIOR,examples,read,save_csv,sha
from research_week_20261204.bounded_visual_metric.objective import RelationalAlignment,profiles

HERE=Path(__file__).resolve().parent


def relation_vectors(query,bank):
    centered=bank-bank.mean(0)
    fixed=centered.square().sum(1)
    fixed=fixed-fixed.mean()
    specific=-2*(query-bank.mean(0))@centered.T
    specific=specific.flatten()
    full=fixed+specific
    assert fixed.norm()>1e-6 and specific.norm()>1e-6
    np.testing.assert_allclose(F.normalize(full,dim=0).detach(),profiles(query,bank).detach(),atol=1e-5,rtol=1e-4)
    return full,fixed,specific


def main():
    out=HERE/('CPU_'+os.environ['SLURM_JOB_ID']);out.mkdir()
    p=read(PRIOR/'plan.json')
    samples=read(p['windows'])['samples']
    task=np.array([s['spec']['task_index'] for s in samples])
    ep=np.array([s['spec']['episode_index'] for s in samples])
    phase=np.array([r['phase']*(1 if i<N else 2) for i,r in enumerate(samples)])
    commands,_=examples(p,samples,ep,task,phase)
    metric=RelationalAlignment('cpu')
    with np.load(p['features']) as a:
        native=torch.from_numpy(a['native_mean'][N:].transpose(0,2,1,3,4).copy()).float()
        vision=torch.from_numpy(a['teacher_mean'][N:])
    rows=[]
    for i in range(len(vision)):
        j=N+i;t=int(task[j])
        chosen=np.flatnonzero(metric.tasks==t)
        assert ep[j] not in metric.episodes[chosen]
        idx=torch.as_tensor(chosen)
        bank=metric.student.raw_bank[idx]
        z=metric.student.encode(native[i:i+1],t).detach().requires_grad_()
        full,bias,specific=relation_vectors(z,bank)
        step=(bank-z.detach()).norm(dim=1).median()*.1
        with torch.no_grad():
            tv=metric.teacher.encode(vision[i:i+1],t)
            query=metric.teacher.bounded(tv)
            tall,tbias,tspec=relation_vectors(query,metric.teacher.bounded_bank[idx])
        perm=np.arange(len(idx))
        for stage in range(3):
            block=np.flatnonzero(metric.phases[chosen]==stage)
            order=np.random.default_rng(4991+t*3+stage).permutation(block);perm[order]=np.roll(order,1)
        assert all(perm!=np.arange(len(perm)))
        def cost(neighbor):
            return float(np.abs(commands[j]-commands[chosen[neighbor]]).mean())
        # Both conditions use the original native Euclidean readout to score the
        # outcome. Changing that scoring distance would add a second intervention.
        original=float(cost(full.argmin()))
        for mode,sv,teacher in [('single',full,tall),('double',specific,tspec)]:
            correct=F.normalize(teacher,dim=0)
            wrong=correct[torch.as_tensor(perm)]
            grads={}
            flags={}
            for name,target in [('correct',correct),('shuffled',wrong)]:
                aux=1-F.normalize(sv,dim=0)@target
                grad=torch.autograd.grad(aux,z,retain_graph=True)[0].detach()
                grads[name]=grad
                with torch.no_grad():
                    moved=z-step*grad/grad.norm()
                    after=profiles(moved,bank)
                    flags[name]=dict(after_MAE=cost(after.argmin()),target_MAE=cost(target.argmin()),loss=float(aux.detach()),
                        new_neighbor=int(chosen[after.argmin()]))
            def cos(a,b):
                return float(F.cosine_similarity(a.reshape(1,-1),b.reshape(1,-1)).detach())
            rows.append(dict(mode=mode,task=t,episode=int(ep[j]),frame=samples[j]['spec']['frame'],
                before_MAE=original,correct_MAE=flags['correct']['after_MAE'],shuffled_MAE=flags['shuffled']['after_MAE'],
                correct_target_MAE=flags['correct']['target_MAE'],shuffled_target_MAE=flags['shuffled']['target_MAE'],
                correct_loss=flags['correct']['loss'],shuffled_loss=flags['shuffled']['loss'],
                correct_shuffled_gradient_cosine=cos(grads['correct'],grads['shuffled']),
                correct_shuffled_profile_cosine=cos(correct,wrong),correct_neighbor=flags['correct']['new_neighbor'],
                shuffled_neighbor=flags['shuffled']['new_neighbor'],orig_neighbor=int(chosen[full.argmin()]),
                native_bias_cosine=cos(full,bias),teacher_bias_cosine=cos(tall,tbias),
                native_specific_over_bias=float(specific.detach().norm()/bias.norm()),teacher_specific_over_bias=float(tspec.norm()/tbias.norm())))
    save_csv(out/'queries.csv',rows)
    metrics={}
    for mode in ('single','double'):
        group=[r for r in rows if r['mode']==mode]
        assert len(group)==142 and len({r['episode'] for r in group})==71
        metrics[mode]={k:float(np.mean([r[k] for r in group])) for k in group[0] if k.endswith(('MAE','loss'))}
        metrics[mode].update({k:float(np.median([r[k] for r in group])) for k in group[0] if k.endswith(('cosine','over_bias'))})
        metrics[mode]['different_outcomes']=sum(r['correct_neighbor']!=r['shuffled_neighbor'] for r in group)
    before=read(HERE.parent/'bounded_visual_metric/heldout_CPU_7549306/completed.json')['summary']
    assert abs(metrics['single']['correct_MAE']-before['bounded_teacher']['after_MAE'])<1e-7
    assert abs(metrics['single']['shuffled_MAE']-before['shuffled_anchor']['after_MAE'])<1e-7
    result=metrics['double']
    passed=result['correct_MAE']<min(result['shuffled_MAE'],result['before_MAE'])
    (out/'completed.json').write_text(json.dumps(dict(held_windows=142,held_episodes=71,training_episodes=308,metrics=metrics,
        qualifies=passed,policy_updates=0,new_rollouts=0,code=sha(__file__),plan=sha(HERE/'plan.md'),rows_sha256=sha(out/'queries.csv')),indent=2))
    print(metrics,passed,flush=True)


if __name__=='__main__':main()
