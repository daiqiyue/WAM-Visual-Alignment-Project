"""Fit all three readouts on identical clean windows and score full held-out episodes."""
import csv
import json
from pathlib import Path
import numpy as np
from .model import ARMS,inputs,command,permute,fit,error

HERE=Path(__file__).resolve().parent
def read(p):return json.loads(Path(p).read_text())
def sha(p):
    import hashlib
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,rows):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)

def main():
    q={}
    sources={}
    records=list(HERE.glob('GPU_*/completed.json'))
    assert len(records)==5 and {read(p)['part'] for p in records}==set(range(5))
    for p in sorted(records,key=lambda p:read(p)['part']):
        r=read(p);file=Path(r['file'])
        assert r['code']==sha(HERE/'extract.py') and r['protocol']==sha(HERE/'protocol.md')
        assert sha(file)==r['sha256'] and r['episodes']==r['native_parity']
        with np.load(file) as f:
            for k in f:q.setdefault(k,[]).append(f[k])
        sources[str(file)]=r['sha256']
    q={k:np.concatenate(v) for k,v in q.items()}
    ep,task,frame,length,tr=(q[k] for k in ('episode','task','frame','length','train'))
    split=read(HERE.parents[2]/'dataset_split_v3.json')['episodes']
    expected={(r['episode_index'],f,r['split']=='train') for r in split if r['split'] in ('train','validation') for f in range(0,r['length']-7,16)}
    assert len(expected)==len(ep) and set(zip(ep,frame,tr))==expected
    assert len(set(ep[tr]))==308 and len(set(ep[~tr]))==71 and set(ep[tr]).isdisjoint(ep[~tr])
    assert all(np.isfinite(v).all() for v in q.values())
    x=inputs(task,q['pose'],q['native'],q['input'])
    delta=q['delta'].astype('float64')
    y=(q['expert']-q['native']).reshape(-1,56)
    phase=np.minimum(2,3*frame//length)
    donors=permute(task[tr],phase[tr],ep[tr])
    out=HERE/'results'
    out.mkdir(exist_ok=True)
    metrics={'native':error(q['native'],q['expert'])}
    future={}
    exported={}
    ids=np.arange(len(ep))[tr]
    save(out/'training_permutation.csv',[dict(episode=ep[i],frame=frame[i],donor_episode=ep[j],donor_frame=frame[j]) for i,j in zip(ids,ids[donors])])
    for name in ARMS:
        target=delta[tr][donors] if name=='shuffled_change' else delta[tr]
        params=fit(x[tr],y[tr],target,ep[tr],name!='action_only')
        for k,v in params.items():exported[name+'_'+k]=v
        pred,z=command(params,x,q['native'])
        metrics[name]=error(pred,q['expert'])
        # The same clean-only auxiliary *probe* evaluates every learned 12-D code.
        # Center/scale and fit it on the training set only, even for the shuffled policy.
        _,index,cnt=np.unique(ep[tr],return_inverse=True,return_counts=True)
        w=1/cnt[index];w=w/w.sum()
        zm=np.average(z[tr],axis=0,weights=w);tm=np.average(delta[tr],axis=0,weights=w)
        zt=z[tr]-zm
        cov=zt.T@(w[:,None]*zt)
        decode=np.linalg.solve(cov+np.eye(12)*max(1e-14,.001*np.trace(cov)/12),zt.T@(w[:,None]*(delta[tr]-tm)))
        future[name]=np.mean(((z-zm)@decode+tm-delta)**2,axis=1)
    future['mean_delta']=np.mean((tm-delta)**2,axis=1)
    file=out/'weights.npz';np.savez_compressed(file,**exported)
    with np.load(file) as checkpoint:
        for name in ARMS:
            params={k[len(name)+1:]:checkpoint[k] for k in checkpoint if k.startswith(name+'_')}
            prediction,_=command(params,x,q['native'])
            np.testing.assert_array_equal(metrics[name],error(prediction,q['expert']))
    rows=[];scores=[]
    for name,vals in metrics.items():
        for i in np.flatnonzero(~tr):
            rows.append(dict(arm=name,episode=ep[i],task=task[i],frame=frame[i],phase=phase[i],joint=vals[i,0],translation=vals[i,1],rotation=vals[i,2],grip=int(round(vals[i,3]*8))))
        for group,mask in [('train',tr),('validation',~tr),*[(f'validation_third_{i+1}',(~tr)&(phase==i)) for i in range(3)]]:
            def avg(v):return np.mean([np.mean(v[mask&(ep==j)],axis=0) for j in np.unique(ep[mask])],axis=0)
            means=avg(vals)
            scores.append(dict(split=group,arm=name,windows=int(mask.sum()),episodes=len(np.unique(ep[mask])),joint=means[0],translation=means[1],
                       rotation=means[2],grip_error=means[3],wrong_grip=int(round(vals[mask,3].sum()*8)),
                       teacher_probe_mse=avg(future.get(name,future['mean_delta'])),mean_delta_mse=avg(future['mean_delta'])))
    save(out/'validation_windows.csv',rows);save(out/'summary.csv',scores)
    full={r['arm']:float(r['joint']) for r in scores if r['split']=='validation'}
    gate=all(full['future_change']<full[n] for n in ('native','action_only','shuffled_change'))
    (out/'completed.json').write_text(json.dumps(dict(verified=True,sources=sources,weights=sha(file),model=sha(HERE/'model.py'),fit=sha(__file__),
         training=5171,validation=1179,held_episodes=71,verified_restored_actions=3*len(ep),eligible=bool(gate),joint=full,protocol=sha(HERE/'protocol.md')),indent=2))
    print(full,'eligible',gate,flush=True)

if __name__=='__main__':main()
