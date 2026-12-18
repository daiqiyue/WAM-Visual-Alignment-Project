"""Held-out clean expert-action readout with identical native information and teacher budget."""
import csv
import json
import os
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy.linalg import solve, svd

from research_week_20261204.clean_action_information.probe import normalized_gram, read, sha, save_csv
from .measure import HERE, PRIOR, N


def main():
    lock=read(HERE/'action_plan.json')
    assert all(sha(k)==h for k,h in lock['sources'].items())
    old=read(PRIOR/'plan.json')
    for p in (old['windows'],old['features'],old['readout'],old['statistics']):
        assert sha(p)==old['sources'][p]
    receipt=read(PRIOR/'CPU_7541608/receipt.json')
    assert receipt['plan_sha256']==sha(PRIOR/'plan.json')
    samples=read(old['windows'])['samples']; specs=[r['spec'] for r in samples]
    tasks=np.array([s['task_index'] for s in specs])
    episodes=np.array([s['episode_index'] for s in specs])
    phases=np.array([r['phase'] if i<N else 2*r['phase'] for i,r in enumerate(samples)])
    assert len(samples)==1066 and not set(episodes[:N]) & set(episodes[N:])
    assert len(set(episodes[:N]))==308 and len(set(episodes[N:]))==71
    stats=read(old['statistics'])['franka']['action']
    labels={}; states={}
    for filename,h in receipt['source_parquet_sha256'].items():
        assert sha(filename)==h
        table=pq.read_table(filename,columns=['frame_index','episode_index','observation.state','action'])
        ep=table['episode_index'][0].as_py()
        assert np.array_equal(table['frame_index'].to_numpy(),np.arange(len(table)))
        for i in np.flatnonzero(episodes==ep):
            t=specs[i]['frame']
            assert specs[i]['split']==('train' if i<N else 'validation') and t==int((len(table)-1)*(.25,.5,.75)[phases[i]])
            states[i]=table['observation.state'][t].as_py()
            a=np.asarray(table['action'][t:t+8].to_pylist(),dtype=np.float32)
            lo,hi=np.array(stats['min']),np.array(stats['max'])
            norm=np.where(stats.get('mask',[True]*7),2*(a-lo)/np.maximum(hi-lo,1e-6)-1,a)
            labels[i]=norm[:,:6].astype(np.float32)
    y=np.stack([labels[i] for i in range(len(samples))])
    pose=np.array([states[i] for i in range(len(samples))])
    pose=np.stack((np.sin(pose),np.cos(pose)),axis=-1).reshape(len(y),-1)
    sd=pose[:N].std(0);pose=(pose-pose[:N].mean(0))/np.where(sd>1e-6,sd,1)
    onehot=np.eye(10)[tasks]
    context=(normalized_gram(np.eye(30)[3*tasks+phases],N)+normalized_gram(onehot[:,:,None]*pose[:,None,:],N))/2
    arrays={k:[] for k in ('native','ridge','scaled_orthogonal','input')}
    geom=list(csv.DictReader((HERE/'CPU_7547980/summary.csv').open()))
    with np.load(old['features'],allow_pickle=False) as source,np.load(old['readout'],allow_pickle=False) as fit:
        teacher=source['teacher_mean'].astype(np.float64)
        native=source['native_mean'].transpose(0,2,1,3,4).reshape(len(y),2,-1).astype(np.float64)
        for v in range(2):
            k=f'view{v}_'
            x=(teacher[:,v]-fit[k+'task_x'][tasks])/fit[k+'x_scale']
            z=(native[:,v]-fit[k+'task_y'][tasks])/fit[k+'y_scale']
            u,s,_=svd(x[:N].T@z[:N],full_matrices=False)
            rank=int(geom[v]['supported_rank'])
            assert np.count_nonzero(s>np.finfo(float).eps*max(x.shape[1],z.shape[1])*s[0])==rank
            xu=x@u[:,:rank];alpha=s[:rank].sum()/np.square(xu[:N]).sum()
            assert np.isclose(alpha,float(geom[v]['global_scale']),rtol=1e-12)
            # Right singular vectors preserve inner products, so these coordinates give the exact linear kernel.
            for name,values in [('native',z),('input',x),('ridge',x@fit[k+'coef']),('scaled_orthogonal',alpha*xu)]:
                arrays[name].append(values)
    gram={k:normalized_gram(np.concatenate(values,axis=1),N) for k,values in arrays.items()}
    history={r['probe']:float(r['MAE']) for r in csv.DictReader((PRIOR/'CPU_7541608/metrics.csv').open())}
    out=HERE/('actions_CPU_'+os.environ['SLURM_JOB_ID'])
    out.mkdir()
    metrics=[];errors={};ep_rows=[]
    for name,features in [('native',['native']),('native_ridge',['native','ridge']),('native_input',['native','input']),
                          ('native_scaled_orthogonal',['native','scaled_orthogonal'])]:
        g=context+sum(gram[k] for k in features)
        center=y[:N].mean(0,dtype=np.float64)
        coef=solve(g[:N,:N]+np.eye(N)*old['ridge'],(y[:N]-center).reshape(N,-1),assume_a='pos')
        pred=(g[N:,:N]@coef).reshape(-1,8,6)+center
        err=np.abs(y[N:]-pred);errors[name]=err.mean(axis=(1,2))
        metrics.append(dict(probe=name,MAE=err.mean(),translation=err[:,:,:3].mean(),rotation=err[:,:,3:].mean()))
    assert abs(metrics[0]['MAE']-history['context_native'])<1e-12 and abs(metrics[1]['MAE']-history['context_native_target'])<1e-12
    contrasts=[]
    for name in ('native_input','native_scaled_orthogonal'):
        for ref in ('native','native_ridge'):
            diff=errors[name]-errors[ref]
            ds=[]
            for ep in sorted(set(episodes[N:])):
                chosen=episodes[N:]==ep
                assert chosen.sum()==2
                ds.append(diff[chosen].mean())
                ep_rows.append(dict(probe=name,reference=ref,episode=ep,task=tasks[N:][chosen][0],delta_MAE=ds[-1]))
            contrasts.append(dict(probe=name,reference=ref,delta_MAE=np.mean(ds),episodes_improved=int(np.sum(np.array(ds)<0)),n=len(ds)))
    for name,data in [('metrics',metrics),('contrasts',contrasts),('episodes',ep_rows)]:save_csv(out/(name+'.csv'),data)
    (out/'completed.json').write_text(json.dumps(dict(plan_sha256=sha(HERE/'action_plan.json'),n_train=N,n_val=142,
        train_episodes=308,val_episodes=71,original_native_and_ridge_reproduced=True,policy_updates=0,rollouts=0,Plus_inputs=0,
        output_sha256={p.name:sha(p) for p in out.glob('*.csv')}),indent=2))
    print(metrics,contrasts,flush=True)


if __name__=='__main__':
    main()
