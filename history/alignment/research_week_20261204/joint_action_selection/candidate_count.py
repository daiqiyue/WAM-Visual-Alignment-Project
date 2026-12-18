"""Oracle-only headroom as the observed candidate set expands, always retaining native."""
from itertools import combinations
from pathlib import Path
import sys
import numpy as np
from .fit import HERE,read,sha,save_csv
from .model import distance

def values(loss):
    return [np.mean([min(loss[0],*[loss[i] for i in extra]) if extra else loss[0] for extra in combinations(range(1,4),k-1)]) for k in range(1,5)]

def main(suite,job=''):
    rows=[]
    if suite=='clean':
        for p,h in read(HERE/'results/completed.json')['source'].items():
            assert sha(p)==h
            with np.load(p) as a:
                for i in np.flatnonzero(~a['train']):
                    rows.append((a['episode'][i],values(distance(a['draws'][i],a['expert'][i]))))
        folder=HERE/'results'
    else:
        folder=HERE/('GPU_'+job)
        src={}
        for k in ('clean','plus'):
            p=folder/(k+'_measurements.npz')
            r=read(folder/(k+'_receipt.json'));assert sha(p)==r['sha256']
            with np.load(p) as z:src[k]={t['case']:(t,z['draws'][i]) for i,t in enumerate(r['items'])}
        for _,(o,draws) in src['plus'].items():
            c,clean=src['clean'][o['parent']]
            assert c['physics']==o['physics'] and c['pose']==o['pose']
            rows.append((o['parent'],values(distance(draws,clean[0]))))
    ids=set(i for i,_ in rows)
    assert (len(ids),len(rows))==((70,210) if suite=='clean' else (20,40))
    v=np.mean([np.mean([val for i,val in rows if i==e],axis=0) for e in ids],axis=0)
    assert all(np.diff(v)<=1e-12)
    table=[dict(candidates=k+1,score=x,independent_groups=len(ids),samples=len(rows),incremental_improvement=0 if k==0 else v[k-1]-x) for k,x in enumerate(v)]
    save_csv(folder/'oracle_candidate_count.csv',table)
    print(table)
if __name__=='__main__':main(*sys.argv[1:])
