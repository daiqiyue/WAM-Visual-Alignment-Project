"""Does clean teacher distance retrieve other demonstrations with useful subsequent commands?"""
import csv
import json
import os
from pathlib import Path

import numpy as np
from scipy.linalg import solve
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr

from research_week_20261204.clean_cross_view.measure import N, PRIOR, examples, normalized_gram, read, save_csv, sha

HERE=Path(__file__).resolve().parent


def main():
    lock=read(HERE/'plan.json')
    assert all(sha(k)==h for k,h in lock['sources'].items())
    plan=read(PRIOR/'plan.json')
    assert all(sha(p)==plan['sources'][p] for p in [plan['windows'],plan['statistics'],plan['features'],plan['readout']])
    samples=read(plan['windows'])['samples']
    task=np.array([r['spec']['task_index'] for r in samples])
    ep=np.array([r['spec']['episode_index'] for r in samples])
    phase=np.array([r['phase']*(1 if i<N else 2) for i,r in enumerate(samples)])
    assert not set(ep[:N]) & set(ep[N:]) and len(set(ep[:N]))==308 and len(set(ep[N:]))==71
    y,context=examples(plan,samples,ep,task,phase)
    actual=y.reshape(len(y),-1).astype(np.float64)
    with np.load(plan['features']) as f,np.load(plan['readout']) as fit:
        teacher=f['teacher_mean'].astype(np.float64)
        native=f['native_mean'].transpose(0,2,1,3,4).reshape(len(y),2,-1).astype(np.float64)
        tx=[];nx=[];kv=[]
        for v in range(2):
            k=f'view{v}_'
            x=(teacher[:,v]-fit[k+'task_x'][task])/fit[k+'x_scale']
            z=(native[:,v]-fit[k+'task_y'][task])/fit[k+'y_scale']
            tx.append(x);nx.append(z);kv.append(x@fit[k+'coef'])
    def joint(views):
        return sum(normalized_gram(a,N) for a in views)/len(views)
    kernels={'context':context,'teacher':joint(tx),'ridge_target':joint(kv),'native':joint(nx)}
    perm=np.arange(N)
    for t in range(10):
        for phase_id in range(3):
            group=np.flatnonzero((task[:N]==t)&(phase[:N]==phase_id))
            s=np.random.default_rng(lock['shuffle_seed']+3*t+phase_id).permutation(group)
            perm[s]=np.roll(s,1)
    assert np.all(perm!=np.arange(N)) and np.array_equal(task[:N],task[perm]) and np.array_equal(phase[:N],phase[perm])
    # Re-evaluate the train-fitted map on bank images as well as queries. Actions of bank neighbors
    # are the original expert commands, never the output of this predictor.
    for name,gram,labels in [('action_teacher',kernels['teacher'],actual[:N]),('action_teacher_shuffled',kernels['teacher'],actual[perm]),
                             ('action_native',kernels['native'],actual[:N])]:
        center=labels.mean(0)
        beta=solve(gram[:N,:N]+np.eye(N)*lock['ridge'],labels-center,assume_a='pos')
        features=gram[:,:N]@beta+center
        kernels[name]=normalized_gram(features,N)
    output=[]
    for i in range(N,len(samples)):
        group=np.flatnonzero((task[:N]==task[i])&(phase[:N]==phase[i]))
        assert len(set(ep[group]))==len(group)>1 and ep[i] not in ep[group]
        diff=np.abs(actual[group]-actual[i]);cost=diff.mean(1)
        for name,g in kernels.items():
            squared=g[i,i]+g[group,group]-2*g[i,group]
            assert squared.min()>-1e-10 and np.isfinite(squared).all()
            nearest=np.argmin(squared)
            # Average rank for exact cost ties; lower percentile is more action-similar.
            pct=((cost<cost[nearest]).sum()+((cost==cost[nearest]).sum()-1)/2)/(len(cost)-1)
            corr=spearmanr(squared,cost).statistic
            assert np.isfinite(corr)
            output.append(dict(method=name,episode=ep[i],task=task[i],phase=phase[i],query_frame=samples[i]['spec']['frame'],
                neighbor_episode=ep[group[nearest]],neighbor_frame=samples[group[nearest]]['spec']['frame'],
                candidates=len(group),neighbor_MAE=cost[nearest],neighbor_translation=diff[nearest].reshape(8,6)[:,:3].mean(),
                neighbor_rotation=diff[nearest].reshape(8,6)[:,3:].mean(),MAE_percentile=pct,pool_spearman=corr,
                uniform_expected_MAE=cost.mean(),best_available_MAE=cost.min()))
    summary=[]
    for name in kernels:
        group=[r for r in output if r['method']==name]
        assert len(group)==142
        summary.append(dict(method=name,**{k:np.mean([r[k] for r in group]) for k in
            ['neighbor_MAE','neighbor_translation','neighbor_rotation','MAE_percentile','pool_spearman','uniform_expected_MAE','best_available_MAE']}))
    out=HERE/('CPU_'+os.environ['SLURM_JOB_ID']);out.mkdir()
    save_csv(out/'queries.csv',output);save_csv(out/'summary.csv',summary)
    (out/'completed.json').write_text(json.dumps(dict(plan_sha256=sha(HERE/'plan.json'),training_episodes=308,
        validation_episodes=71,train_windows=N,validation_windows=142,scope='offline neighbor retrieval, previously used clean validation',
        training_Plus_inputs=0,new_rollouts=0,policy_updates=0,files={p.name:sha(p) for p in out.glob('*.csv')}),indent=2))
    print(summary,flush=True)


if __name__=='__main__':main()
