"""Independent tabulation from small raw metadata, with direct indexed bootstrap."""
import json,csv,gzip,hashlib,io
from pathlib import Path
from itertools import product
from collections import Counter
import numpy as np
from estimand import put,cpu
DIR=Path(__file__).resolve().parent
def report():
    cpu();fs=['accept.npz']+[f'batch{k:03d}.npz'for k in range(128)]
    all_rows={}
    cond=['clean','light','texture','sensor']
    arms=['equal','continuous','kernel']
    tasks=[0,1,4,5,6,7]
    def tab(k):
        with open(DIR/k)as f:return list(csv.DictReader(f))
    def load(k):return json.loads((DIR/k).read_bytes())
    def check(a,b):assert np.max(abs(np.array(a,dtype=float)-np.array(b,dtype=float)))<=1e-10,(a,b)
    plan=load('cases.json')['cases']
    assert [(q['t'],q['seed'])for q in plan]==[(t,1201521000+1000*t+j)for t in tasks for j in range(128)]
    for name in fs:
        with np.load(DIR/name,allow_pickle=False)as z:
            data=json.loads(z['json'].tobytes())
            cursor=0;seq=z['commands']
            for r in data['rows']:
                if name=='accept.npz':assert r['runs'][::-1]==r['replays']
                assert len(set(q['donor']for q in r['runs']))==len(set(q['initial']for q in r['runs']))==1
                for arm,hit in zip(arms,r['runs']):
                    i=r['index'];key=(r['t'],r['seed'],i//4,cond[i%4],arm)
                    assert key not in all_rows and hit['hit']==int(all(hit['goals']))
                    assert hashlib.sha256(seq[cursor:cursor+hit['steps']].tobytes()).hexdigest()==hit['cmd']
                    cursor+=hit['steps']
                    all_rows[key]=hit
            assert cursor==len(seq)
    assert len(all_rows)==18432
    with gzip.open(DIR/'rollouts.csv.gz','rt')as f:
        done=set()
        for row in csv.DictReader(f):
            key=int(row['task']),int(row['seed']),int(row['fold']),row['view'],row['arm']
            assert key not in done
            done.add(key);y=all_rows[key]
            assert row['initial']==y['initial']and row['terminal']==y['terminal']and row['cmd']==y['cmd']and row['field']==y['field']
            assert int(row['success'])==y['hit']and int(row['steps'])==y['steps']and int(row['donor'])==y['donor']
        assert done==set(all_rows)
    total=np.zeros((6,128,2,4,3),np.int16)
    for (t,s,f,v,a),r in all_rows.items():total[tasks.index(t),s%1000,f,cond.index(v),arms.index(a)]=int(all(r['goals']))
    counts=tab('success.csv');assert len(counts)==18
    # Each vector is a sum over paired folds within a physical start. Integer indicator arithmetic avoids subtracting means.
    cols=[];marg=[];expected=[]
    for row in counts:
        i=arms.index(row['first']);j=arms.index(row['second']);scope=row['part']
        if scope in cond: ids=[cond.index(scope)]
        else: ids=[1,2,3]
        a=np.take(total[...,i],ids,axis=3);b=np.take(total[...,j],ids,axis=3)
        if scope=='edited_minus_clean':
            a=a-total[:,:,:,0,i,None];b=b-total[:,:,:,0,j,None]
        else:
            for key,num in dict(n=a.size,ok1=a.sum(),ok2=b.sum(),gains=(a>b).sum(),losses=(a<b).sum(),both=(a*b).sum(),neither=((1-a)*(1-b)).sum()).items():
                assert int(row[key])==num
        check([row['first_mean'],row['second_mean']],[a.mean(),b.mean()])
        d=a-b
        check([row['fold0'],row['fold1']],d.mean((0,1,3)))
        tv=d.mean((1,2,3))
        check([row['omit_min'],row['omit_max']],[(tv.sum()-tv.max())/5,(tv.sum()-tv.min())/5])
        cols.append(d.sum((2,3)))
        marg.append(d.size);expected.append([row[k]for k in ['diff','lo','hi']])
    rng=np.random.Generator(np.random.PCG64(15122673))
    v=np.stack(cols,axis=-1).astype(np.int16);agg=np.zeros((20000,len(cols)),int)
    for block in v:
        for j in range(0,20000,200):
            draw=rng.integers(128,size=(200,128))
            agg[j:j+200]+=block[draw].sum(1)
    out=np.array([v.sum((0,1)),*np.percentile(agg,[2.5,97.5],axis=0)]).T/np.array(marg)[:,None]
    check(expected,out)
    for row in tab('joint_strata.csv'):
        if row['group']!='all':continue
        match,=[q for q in counts if q['part']=='edited' and q['first']==row['first'] and q['second']==row['second']]
        assert all(row[k]==match[k]for k in ('n','ok1','ok2','gains','losses'))
    d=load('main.json')
    assert d['primary_supported']==(d['primary']['lo']>0)
    assert d['incremental_supported']==(d['increment']['lo']>0)
    assert d['specific_supported']==(d['primary_supported'] and d['interaction']['lo']>0)
    delta=float(abs(np.asarray(expected,float)-out).max())
    put('audit.json',dict(physical_starts=len(set(r['initial']for r in all_rows.values())),count=len(all_rows),paired_contrasts=len(cols),max_abs_deviation=delta,bootstrap_draws=20000))
    print('PASS independent paired labels and direct bootstrap',len(all_rows),len(cols),delta)
if __name__=='__main__':report()
