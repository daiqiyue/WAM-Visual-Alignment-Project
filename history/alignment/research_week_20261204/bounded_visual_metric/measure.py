"""Fit a bounded action-sensitive metric on top of complete frozen visual features."""
import csv
import json
import os
from pathlib import Path

import numpy as np
from scipy.linalg import solve

from research_week_20261204.clean_action_neighbors.measure import N, PRIOR, examples, normalized_gram, read, save_csv, sha

HERE=Path(__file__).resolve().parent
OLD=HERE.parent/'clean_action_neighbors'


def fit(kernel, labels):
    centered=labels-labels.mean(axis=0)
    beta=solve(kernel[:N,:N]+np.eye(N), centered, assume_a='pos')
    motion=kernel[:,:N]@beta
    scale=np.square(motion[:N]-motion[:N].mean(axis=0)).sum()/N
    g=normalized_gram(motion,N)
    # K = X X^T. The squared spectral norm of X_train^T beta / sqrt(scale)
    # is the largest eigenvalue of this 48 by 48 matrix.
    norm2=np.linalg.eigvalsh(beta.T@kernel[:N,:N]@beta/scale)[-1]
    assert norm2>0 and np.isfinite(norm2)
    return g,1/norm2


def main():
    out=HERE/('CPU_'+os.environ['SLURM_JOB_ID']);out.mkdir()
    plan=read(PRIOR/'plan.json')
    for k in ['windows','statistics','features','readout']:
        assert sha(plan[k])==plan['sources'][plan[k]]
    prev=read(OLD/'plan.json')
    assert prev['ridge']==1 and all(sha(p)==d for p,d in prev['sources'].items())
    window=read(plan['windows'])['samples']
    task=np.array([r['spec']['task_index'] for r in window])
    episode=np.array([r['spec']['episode_index'] for r in window])
    phase=np.array([r['phase']*(1 if i<N else 2) for i,r in enumerate(window)])
    assert len(set(episode[:N]))==308 and len(set(episode[N:]))==71 and not set(episode[:N])&set(episode[N:])
    actions,_=examples(plan,window,episode,task,phase)
    y=actions.reshape(len(window),-1).astype('float64')
    perm=np.arange(N)
    for t in range(10):
        for h in range(3):
            i=np.flatnonzero((task[:N]==t)&(phase[:N]==h))
            order=np.random.default_rng(prev['shuffle_seed']+3*t+h).permutation(i)
            perm[order]=np.roll(order,1)
    assert np.all(perm!=np.arange(N)) and np.array_equal(task[perm],task[:N]) and np.array_equal(phase[perm],phase[:N])
    kernels={};weights={}
    with np.load(plan['features']) as f,np.load(plan['readout']) as stats:
        for name,key,arr in [('teacher','x',f['teacher_mean']),('native','y',f['native_mean'].transpose(0,2,1,3,4))]:
            raw=arr.reshape(len(y),2,-1)
            parts=[]
            for v in range(2):
                prefix=f'view{v}_'
                x=(raw[:,v].astype('float64')-stats[prefix+'task_'+key][task])/stats[prefix+key+'_scale']
                parts.append(normalized_gram(x,N))
            g=sum(parts)/2
            kernels[name]=g
            for extra,labels in [('',y[:N]),('_shuffled',y[perm])]:
                a,w=fit(g,labels)
                suffix=name+extra
                kernels['action_'+suffix]=a
                kernels['bounded_'+suffix]=g+w*a
                weights[suffix]=w
                dr=np.diag(g)[:,None]+np.diag(g)-2*g
                da=(np.diag(a)[:,None]+np.diag(a)-2*a)*w
                assert np.max(da-dr)<1e-8 and da.min()>-1e-8
    vals=[]
    for mode in ['task_only','task_and_phase']:
        for i in range(N,len(y)):
            bank=np.flatnonzero((task[:N]==task[i])&((phase[:N]==phase[i]) if mode=='task_and_phase' else True))
            assert not np.any(episode[bank]==episode[i])
            for name,g in kernels.items():
                dist=np.diag(g)[bank]+g[i,i]-2*g[i,bank]
                j=bank[np.argmin(dist)]
                error=np.abs(actions[j]-actions[i])
                vals.append(dict(bank=mode,method=name,task=int(task[i]),episode=int(episode[i]),frame=window[i]['spec']['frame'],
                                 neighbor=int(episode[j]),neighbor_frame=window[j]['spec']['frame'],bank_windows=len(bank),MAE=float(error.mean()),
                                 translation=float(error[:,:3].mean()),rotation=float(error[:,3:].mean())))
    def metric(mode,name,key):
        return float(np.mean([r[key] for r in vals if r['method']==name and r['bank']==mode]))
    measures=[]
    for mode in ['task_only','task_and_phase']:
        for name in kernels:
            measures.append(dict(bank=mode,method=name,**{k:metric(mode,name,k) for k in ('MAE','translation','rotation')}))
    with (OLD/'CPU_7548548/summary.csv').open() as f:
        for r in csv.DictReader(f):
            if r['method'] in kernels:
                assert abs(metric('task_and_phase',r['method'],'MAE')-float(r['neighbor_MAE']))<1e-7
    start=OLD/'starts_GPU_7548617'
    lock=read(start/'completed.json')
    assert sha(start/'cases.csv')==lock['files']['cases.csv'] and lock['exact_common_checkpoint_first_actions']==140
    with (start/'cases.csv').open() as f:
        archived={(r['method'],r['case']):r for r in csv.DictReader(f)}
    ids=sorted(c for m,c in archived if m=='teacher')
    assert len(ids)==120
    results=[];summary={}
    for name,base,action in [('bounded_teacher','teacher','action_teacher'),('bounded_teacher_shuffled','teacher','action_teacher_shuffled'),('bounded_native','native','action_native')]:
        weight=weights[name.removeprefix('bounded_')]
        for case in ids:
            a,b=archived[base,case],archived[action,case]
            d={}
            for k in ['direct','alternative','clean_separation']:
                orig=float(a[k])**2;delta=weight*float(b[k])**2
                assert 0<=delta<=orig+1e-8
                d[k]=float(np.sqrt(orig+delta))
            results.append(dict(method=name,case=case,category=a['category'],correct=int(d['direct']<d['alternative']),tie=int(d['direct']==d['alternative']),raw_correct=int(a['correct']),action_only_correct=int(b['correct']),**d))
        s=[r for r in results if r['method']==name]
        summary[name]={cat:sum(r['correct'] for r in s if r['category']==cat) for cat in sorted({r['category'] for r in s})}
        summary[name]['total']=sum(r['correct'] for r in s)
        summary[name]['raw_total']=sum(r['raw_correct'] for r in s)
    clean_ok=metric('task_only','bounded_teacher','MAE')<min(metric('task_only',m,'MAE') for m in ('teacher','bounded_teacher_shuffled'))
    opening_ok=summary['bounded_teacher']['total']>=summary['bounded_teacher']['raw_total']
    save_csv(out/'queries.csv',vals);save_csv(out/'metrics.csv',measures);save_csv(out/'starts.csv',results)
    result=dict(job=os.environ['SLURM_JOB_ID'],plan_sha256=sha(HERE/'plan.md'),method_sha256=sha(__file__),weights=weights,
        train_episodes=308,train_windows=N,held_episodes=71,held_windows=len(y)-N,no_Plus_training=True,
        clean_gate=bool(clean_ok),opening_gate=bool(opening_ok),passes=bool(clean_ok and opening_ok),starts=summary,
        starts_source_sha256=sha(start/'completed.json'),policy_updates=0,new_rollouts=0,files={p.name:sha(p) for p in out.glob('*.csv')})
    (out/'completed.json').write_text(json.dumps(result,indent=2))
    print(measures,summary,clean_ok,opening_ok,flush=True)


if __name__=='__main__':
    main()
