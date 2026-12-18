"""Fit a clean shared low-rank map for a native action-flow update."""
import csv
import hashlib
import json
import sys
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
PRIOR=HERE.parent/'joint_action_selection'

def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def standardize(x):
    mean=x.mean(axis=0);scale=x.std(axis=0)
    scale[scale<1e-6]=1.
    return (x-mean)/scale, mean, scale

def solve(x,y):
    return np.linalg.solve(x.T@x+.1*len(x)*np.eye(x.shape[1]),x.T@y)

def train(jobs):
    from .sampling import body,infer
    native=read(PRIOR/'results/completed.json')['source']
    rows=[];images=[];targets=[];keys=[]
    for shard,job in enumerate(jobs):
        base=HERE/('GPU_'+job);file=base/'states.csv';receipt=read(base/'completed.json')
        assert receipt['stage']=='extract' and receipt['shard']==shard and sha(file)==receipt['file'] and receipt['protocol']==sha(HERE/'protocol.md')
        states=np.loadtxt(file,delimiter=',')
        for task in range(shard*5,shard*5+5):
            p,=[Path(f) for f in native if f.endswith(f'/task_{task}.npz')]
            assert sha(p)==native[str(p)]
            with np.load(p) as d:
                subset=states[states[:,0]==task]
                assert len(subset)==len(d['train'])
                for i,s in enumerate(subset):
                    t,ep,frame,block,tr=s[:5].astype(int)
                    assert tuple(s[1:5])==(d['episode'][i],d['frame'][i],d['block'][i],d['train'][i])
                    rows.append(body(task,d['pose'][i],block,s[5:61]));images.append(d['visual'][i])
                    targets.append(d['expert'][i].ravel()-s[61:])
                    keys.append((ep,frame,block,task,bool(tr)))
    x,z,y=map(lambda a:np.array(a,dtype=np.float64),(rows,images,targets))
    ep,frame,block,task,group=np.asarray(keys).T
    tr=group.astype(bool);n=len(x);assert n==1134 and sum(tr)==924
    assert len(set(ep[tr]))==308 and len(set(ep[~tr]))==70 and set(ep[tr]).isdisjoint(ep[~tr])
    assert len(set(zip(ep,frame)))==n and all(np.isfinite(v).all() for v in (x,z,y))
    a,xm,xs=standardize(x[tr])
    bias=y[tr].mean(axis=0);w=solve(a,y[tr]-bias);res=y[tr]-bias-a@w
    pars=dict(xmean=xm,xscale=xs,bias=bias,body=w,bound=np.quantile(np.abs(y[tr]),.95,axis=0))
    shuffled=z.copy()
    for t in range(10):
        for b in range(3):
            ix=np.where(tr&(task==t)&(block==b))[0];ix=ix[np.argsort(ep[ix])]
            assert len(set(ep[ix]))==len(ix)>1
            shuffled[ix]=z[np.roll(ix,1)]
    for arm,im in [('dino',z),('shuffled',shuffled)]:
        centered,avg,std=standardize(im[tr])
        zx=solve(a,centered);features=centered-a@zx
        weight=solve(features,res)
        # Reduced-rank ridge solution using the penalized metric on input weights.
        gram=features.T@features+.1*len(features)*np.eye(features.shape[1])
        _,_,vt=np.linalg.svd(np.linalg.cholesky(gram).T@weight,full_matrices=False)
        right=vt[:4];left=weight@right.T
        pars.update({arm+'_'+k:v for k,v in dict(zmean=avg,zscale=std,zx=zx,left=left,right=right).items()})
    out=HERE/'fit';out.mkdir()
    path=out/'weights.npz';np.savez_compressed(path,**pars)
    with np.load(path,allow_pickle=False) as store:restored=dict(store)
    results=[]
    for label,g in [('train',tr),('validation',~tr)]:
        for arm in ('native','body','dino','shuffled'):
            io=shuffled if label=='train' and arm=='shuffled' else z
            preds=[]
            for i in np.flatnonzero(g):
                if arm=='native':pred=np.zeros(56)
                else:
                    pred=infer(pars,arm,x[i],io[i]).ravel()
                    np.testing.assert_array_equal(pred,infer(restored,arm,x[i],io[i]).ravel())
                preds.append(pred)
            errors=np.abs(y[g]-preds).reshape((-1,8,7))
            results.append(dict(split=label,arm=arm,n=int(g.sum()),translation=errors[:,:,:3].mean(),rotation=errors[:,:,3:6].mean(),continuous_grip=errors[:,:,6].mean()))
    with (out/'residual_fit.csv').open('w',newline='') as h:
        wr=csv.DictWriter(h,fieldnames=list(results[0]));wr.writeheader();wr.writerows(results)
    (out/'completed.json').write_text(json.dumps(dict(weights=sha(path),clean_train=308,clean_validation=70,sources=jobs,training_windows=924,held_out_windows=210,restore_checks=3*n,protocol=sha(HERE/'protocol.md')),indent=2))
if __name__=='__main__':train(sys.argv[1:])
