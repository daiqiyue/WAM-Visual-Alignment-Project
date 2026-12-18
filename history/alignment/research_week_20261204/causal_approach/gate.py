"""Episode-balanced, causal identification of the first pregrasp window."""
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.spatial.transform import Rotation

HERE=Path(__file__).resolve().parent

def read(path):return json.loads(Path(path).read_bytes())
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def save_csv(path,rows):
    with path.open('w') as f:
        wr=csv.DictWriter(f,fieldnames=rows[0]);wr.writeheader();wr.writerows(rows)

def features(now,past,steps):
    now,past=map(np.atleast_2d,(now,past))
    rot=Rotation.from_rotvec(now[:,3:6]).as_matrix()[:,:,:2].reshape(len(now),6)
    width=now[:,6]-now[:,7];before=past[:,6]-past[:,7]
    return np.column_stack((100*now[:,:3],rot,100*width,100*(now[:,:3]-past[:,:3]),100*(width-before),steps))

def timeline(r):
    s=np.asarray(r['observations'],dtype=float);ticks=np.arange(len(s))*8
    return features(s,np.concatenate((s[:1],s[:-1])),ticks),ticks

def train(records):
    feat=[];labels=[];w=[]
    for r in records:
        x,t=timeline(r);keep=t<=r['contact']+16;y=t[keep]>=r['contact']-24
        if y.all() or not y.any():raise ValueError('no negative/positive phase')
        feat.extend(x[keep]);labels.extend(y)
        w.extend(np.where(y,.5/max(1,y.sum()),.5/max(1,(~y).sum())))
    x=np.asarray(feat);y=np.asarray(labels,float);w=np.asarray(w)/len(records)
    mu=np.average(x,axis=0,weights=w);sd=np.maximum(np.sqrt(np.average((x-mu)**2,axis=0,weights=w)),1e-4)
    z=(x-mu)/sd;design=np.c_[np.ones(len(x)),z]
    def objective(b):
        h=design@b
        penalty=.06*np.dot(b[1:],b[1:])/2
        return np.dot(w,np.logaddexp(0,h)-y*h)+penalty,design.T@(w*(expit(h)-y))+.06*np.r_[0,b[1:]]
    result=minimize(objective,np.zeros(design.shape[1]),method='L-BFGS-B',jac=True,options={'gtol':1e-9,'ftol':1e-13,'maxiter':300})
    assert result.success and np.max(np.abs(result.jac))<1e-5
    anchors=[8*int(np.ceil((r['contact']-24)/8)) for r in records]
    return dict(mean=mu.tolist(),scale=sd.tolist(),coef=result.x[1:].tolist(),bias=float(result.x[0]),clock=8*int(np.floor(np.median(anchors)/8+.5)))

def score(x,p):
    return expit(p['bias']+((x-p['mean'])/p['scale'])@p['coef'])

class OnlineGate:
    def __init__(self,params):
        self.p=params
        self.prev=None
        self.trigger=None
        self.step=0
    def advance(self,pose):
        now=np.asarray(pose,dtype=float)
        history=now if self.prev is None else self.prev
        p=float(score(features(now,history,self.step),self.p)[0])
        if self.trigger is None and p>=.5:self.trigger=self.step
        active=self.trigger is not None and self.step-self.trigger in (0,8,16)
        self.prev=now.copy();self.step+=8
        return p,active

def main(job):
    src=HERE/('CPU_'+job)
    out=HERE/('stage_'+job);out.mkdir()
    params={};rows=[];windows=[];population=set()
    for task in range(10):
        f=src/f'task_{task}.json';assert sha(f)==read(src/f'receipt_{task}.json')['sha256']
        rr=read(f);ids={r['episode'] for r in rr}
        assert not population.intersection(ids) and len(ids)==len(rr);population|=ids
        tr=[r for r in rr if r['split']=='train'];va=[r for r in rr if r['split']=='validation']
        p=train(tr);params[str(task)]=p
        for r in va:
            x,t=timeline(r);pr=score(x,p);inds=np.flatnonzero(pr>=.5)
            trigger=int(t[inds[0]]) if len(inds) else None
            online=OnlineGate(p)
            live=[online.advance(v) for v in r['observations']]
            np.testing.assert_allclose([v[0] for v in live],pr,atol=1e-12)
            assert online.trigger==trigger
            c=r['contact'];ideal=int(8*np.ceil((c-24)/8))
            for method,start in [('clock',p['clock']),('observed',trigger)]:
                targets=[] if start is None else [q for q in (start,start+8,start+16) if q+3<r['steps']]
                if method=='observed':assert targets==[int(q) for q,(_,active) in zip(t,live) if active and q+3<r['steps']]
                hit=sum(c-24<=q<c for q in targets)
                rows.append(dict(task=task,episode=r['episode'],method=method,contact=c,ideal=ideal,trigger=start,
                        blocks=len(targets),hits=hit,after_contact=sum(q>=c for q in targets),timing_error=None if start is None else abs(ideal-start)))
                for q in targets:
                    windows.append(dict(task=task,episode=r['episode'],raw_demo=r['raw_demo'],frame=q,trigger=start,method=method,
                                        before_contact=c-q,pose=r['observations'][q//8]))
    assert len(population)==378 and len(rows)==140
    (out/'parameters.json').write_text(json.dumps(params))
    save_csv(out/'cases.csv',rows)
    (out/'windows.json').write_text(json.dumps(windows))
    metrics={}
    for m in ('clock','observed'):
        part=[r for r in rows if r['method']==m]
        e=[r['timing_error'] for r in part if r['trigger'] is not None]
        metrics[m]=dict(episodes=len(part),triggered=len(e),hits=sum(r['hits'] for r in part),total=sum(r['blocks'] for r in part),
                        all_three=sum(r['hits']==3 for r in part),median_abs_error=float(np.median(e)),mean_abs_error=float(np.mean(e)),
                        after_contact=sum(r['after_contact'] for r in part))
    passed=metrics['observed']['hits']>metrics['clock']['hits']
    (out/'completed.json').write_text(json.dumps(dict(clean_train=308,clean_val=70,metrics=metrics,passes_timing=passed,
            cases_sha256=sha(out/'cases.csv'),parameters_sha256=sha(out/'parameters.json'),windows_sha256=sha(out/'windows.json'),
            gate_source_sha256=sha(__file__),protocol=sha(HERE/'protocol.md')),indent=2))
    print(metrics,passed)
if __name__=='__main__':main(sys.argv[1])
