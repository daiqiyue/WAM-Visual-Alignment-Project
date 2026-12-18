"""Offline linear probes of action information in the frozen clean visual targets."""
import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy.linalg import solve

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
def read(p):
    return json.loads(Path(p).read_bytes())

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def save_csv(path, rows):
    with path.open('x', newline='') as f:
        w = csv.DictWriter(f, fieldnames=rows[0]); w.writeheader(); w.writerows(rows)

def normalized_gram(features, n):
    x = np.asarray(features, dtype=np.float64).reshape(len(features), -1)
    x = x - x[:n].mean(axis=0)
    scale = np.einsum('ij,ij->', x[:n], x[:n]) / n
    assert scale > 0
    return x @ x.T / scale

def main():
    plan = read(HERE/'plan.json')
    assert all(sha(p) == s for p,s in plan['sources'].items())
    samples = read(plan['windows'])['samples']
    split = read(ROOT/'dataset_split_v3.json')
    stats = read(plan['statistics'])['franka']['action']
    episode_info = {e['episode_index']:e for e in split['episodes']}
    n = 924
    episode = np.array([r['spec']['episode_index'] for r in samples])
    task = np.array([r['spec']['task_index'] for r in samples])
    phase = np.array([int(r['phase']) if i<n else 2*int(r['phase']) for i,r in enumerate(samples)])
    assert len(set(episode[:n]))==308 and len(set(episode[n:]))==71 and not set(episode[:n]) & set(episode[n:])
    data = ROOT/'phase1/assets'/split['repo_id']/'data/chunk-000'
    state, labels = {}, {}
    sources = {}
    for ep in np.unique(episode):
        file = data/f'episode_{ep:06d}.parquet'
        tbl = pq.read_table(file,columns=['episode_index','frame_index','observation.state','action'])
        sources[str(file)] = sha(file)
        assert np.all(tbl['episode_index'].to_numpy()==ep)
        assert np.array_equal(tbl['frame_index'].to_numpy(),np.arange(len(tbl)))
        info=episode_info[ep]
        assert info['length']==len(tbl)
        for i in np.flatnonzero(episode==ep):
            r=samples[i]['spec'];t=r['frame'];sp='train' if i<n else 'validation'
            assert info['split']==r['split']==sp and info['task_index']==task[i] and t+8<=len(tbl)
            assert t==int((len(tbl)-1)*(.25,.5,.75)[phase[i]])
            state[i]=tbl['observation.state'][t].as_py()
            raw=np.asarray(tbl['action'][t:t+8].to_pylist(),dtype=np.float32)
            lo,hi=np.array(stats['min']),np.array(stats['max'])
            norm=np.where(np.array(stats.get('mask',[True]*7)),2*(raw-lo)/np.maximum(hi-lo,1e-6)-1,raw)
            assert norm.shape==(8,7)
            labels[i]=norm[:,:6].astype(np.float32)
    state=np.array([state[i] for i in range(len(samples))]);y=np.stack([labels[i] for i in range(len(samples))])
    assert len(y)==1066 and np.isfinite(y).all()
    onehot=np.eye(10)[task]
    joint=np.eye(30)[3*task+phase]
    proprio=np.stack([np.sin(state),np.cos(state)],axis=-1).reshape(len(y),-1)
    sd=proprio[:n].std(0)
    proprio=(proprio-proprio[:n].mean(0))/np.where(sd>1e-6,sd,1)
    context=(normalized_gram(joint,n)+normalized_gram(onehot[:,:,None]*proprio[:,None,:],n))/2
    with np.load(plan['features']) as data, np.load(plan['readout']) as fit:
        teacher=data['teacher_mean'].astype(np.float64)
        native=data['native_mean'].transpose(0,2,1,3,4).reshape(len(y),2,-1).astype(np.float64)
        projected=[]; native_scaled=[]; original=[]
        for view in range(2):
            key=f'view{view}_'
            x=(teacher[:,view]-fit[key+'task_x'][task])/fit[key+'x_scale']
            original.append(x);projected.append(x@fit[key+'coef'])
            native_scaled.append((native[:,view]-fit[key+'task_y'][task])/fit[key+'y_scale'])
        raw_gram=normalized_gram(np.concatenate(original,axis=1),n)
        target=normalized_gram(np.concatenate(projected,axis=1),n)
        policy=normalized_gram(np.concatenate(native_scaled,axis=1),n)
    # Shuffle only the training target within each task and the same progress bin.
    perm=np.arange(len(y))
    for t in range(10):
        for ph in range(3):
            group=np.flatnonzero((task[:n]==t)&(phase[:n]==ph))
            assert len(group)>1
            order=np.random.default_rng(plan['shuffle_seed']+3*t+ph).permutation(group)
            perm[order]=np.roll(order,1)
    assert np.all(perm[:n]!=np.arange(n)) and np.array_equal(perm[n:],np.arange(n,len(y)))
    ks={'context':context,'context_raw_teacher':context+raw_gram,'context_alignment_target':context+target,
        'context_shuffled_train_target':context+target[np.ix_(perm,perm)],'context_native':context+policy,
        'context_native_target':context+policy+target}
    assert list(ks)==plan['probes']
    rows=[];windows=[];errors={}
    center=y[:n].mean(axis=0,dtype=np.float64)
    for name,k in ks.items():
        fitted=solve(k[:n,:n]+plan['ridge']*np.eye(n),(y[:n]-center).reshape(n,-1),assume_a='pos')
        pred=(k[n:,:n]@fitted).reshape(-1,8,6)+center
        err=np.abs(y[n:]-pred)
        errors[name]=err.mean(axis=(1,2))
        for i,mat in enumerate(err):
            spec=samples[n+i]['spec']
            windows.append(dict(probe=name,episode=int(episode[n+i]),task=int(task[n+i]),frame=spec['frame'],
                                MAE=mat.mean(),translation_MAE=mat[:,:3].mean(),rotation_MAE=mat[:,3:].mean()))
        rows.append(dict(probe=name,MAE=err.mean(),translation_MAE=err[:,:,:3].mean(),rotation_MAE=err[:,:,3:].mean()))
    contrasts=[];episodes=[]
    for a,b in plan['contrasts']:
        delta=errors[a]-errors[b]
        per=[]
        for ep in sorted(set(episode[n:])):
            ix=np.flatnonzero(episode[n:]==ep); assert len(ix)==2
            diff=delta[ix].mean();per.append(diff)
            episodes.append(dict(probe=a,comparison=b,episode=int(ep),task=int(task[n+ix[0]]),MAE_delta=diff))
        contrasts.append(dict(probe=a,comparison=b,MAE_delta=np.mean(per),episodes_improved=int((np.array(per)<0).sum()),episodes=len(per)))
    out=HERE/('CPU_'+os.environ['SLURM_JOB_ID'])
    out.mkdir();save_csv(out/'metrics.csv',rows);save_csv(out/'paired.csv',contrasts)
    save_csv(out/'windows.csv',windows);save_csv(out/'episodes.csv',episodes)
    (out/'receipt.json').write_text(json.dumps(dict(plan_sha256=sha(HERE/'plan.json'),source_parquet_sha256=sources,
        train_episodes=308,validation_episodes=71,train_windows=924,validation_windows=142,policy_updates=0,
        new_rollouts=0,metrics=rows,paired=contrasts),indent=2)+'\n')
    print(rows,contrasts,flush=True)
if __name__=='__main__':main()
