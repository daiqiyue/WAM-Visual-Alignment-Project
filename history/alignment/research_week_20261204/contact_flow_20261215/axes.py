"""Exploratory transmission of location differences in paired physical continuations."""
import csv,hashlib,io,json,struct
from pathlib import Path
from collections import defaultdict
import numpy as np
ROOT=Path(__file__).resolve().parent
def rows(n):return list(csv.DictReader(io.StringIO((ROOT/n).read_text())))
def streams(tag):
    with (ROOT/f'actions_{tag}.bin').open('rb')as f:
        while True:
            p=f.read(8)
            if not p:break
            n,=struct.unpack('>Q',p)
            dig=f.read(32);b=f.read(n)
            assert len(b)==n and hashlib.sha256(b).digest()==dig
            with np.load(io.BytesIO(b),allow_pickle=False)as z:yield json.loads(z['meta'].tobytes()),z['cmd']
def make():
    h=np.array(json.loads((ROOT/'calibration.json').read_text())['w'])
    def weight(n):return np.r_[np.cumsum(h[:n])[::-1],np.zeros(8-n)]*1000.
    pairs={p['case']:p for p in rows('all_pairs.csv')}
    r={(p['case'],p['arm'],p['scope']):p for p in rows('local.csv')}
    result=[]
    for tag in ['pilot',*map(str,range(12))]:
        g=defaultdict(dict)
        for v,x in streams(tag):g[v['case']][v['arm']]=v
        with np.load(ROOT/f'fork_{tag}.npz',allow_pickle=False)as z:
            for c,arms in g.items():
                p=pairs[c]
                assert set(arms)==set('ALCB')
                def collect(a,s):
                    row=r[c,a,s];k=int(row['k']);u=arms[a]['packets'][k//8]
                    path=z[c+'_'+a+'_'+s]
                    assert path.shape==(4,9,3)
                    assert np.array_equal(path[0],np.asarray(arms[a]['wrist'])[k:k+9])
                    return row,u,path
                for kind in ['L','C','A','raw']:
                    scope='approach'if kind=='raw'else 'common'
                    found=(c,'B',scope)in r
                    obj=dict(case=c,task=p['task'],view=p['view'],state=p['state'],contrast='B-'+kind,available=int(found),k='',n='')
                    m=np.zeros((6,2))
                    if found:
                        row,b,paths=collect('B',scope)
                        n=int(row['n'])
                        if kind!='raw':
                            q,l,other=collect(kind,scope)
                            assert row['anchor']==q['anchor'] and row['k']==q['k'] and b['raw']==l['raw']
                            np.testing.assert_array_equal(paths[1],other[1])
                            n=min(n,int(q['n']))
                        else:
                            other=np.stack([paths[1]]*4)
                            l=dict(requested=np.zeros((8,2)),entered=np.zeros((8,2)),output=b['raw'])
                        assert 0<n<=8
                        obj.update(n=n,k=row['k'])
                        for j,key in enumerate(('requested','entered','output')):
                            m[j]=weight(n)@(np.asarray(b[key])[:,:2]-np.asarray(l[key])[:,:2])
                        m[3:]=1000.*(paths[[0,2,3],n,:2]-other[[0,2,3],n,:2])
                    elif scope=='common':assert p['first_k']==''
                    for x,name in zip(m,['requested','entered','command','wrist','direct','xy']):
                        for i,ch in enumerate('xy'):obj[name+'_'+ch]=x[i]
                    result.append(obj)
    assert len(result)==4*len(pairs)==288
    return result
def summarize(rows):
    starts=sorted({(int(x['task']),x['state'])for x in rows})
    assert len(starts)==24 and len(set(t for t,s in starts))==6
    bins={s:i for i,(t,s)in enumerate(starts)}
    assert len(bins)==24
    rng=np.random.default_rng(15122409)
    ids=(rng.integers(4,size=(20000,6,4))+np.arange(6)[None,:,None]*4).reshape(20000,24)
    weights=np.array([(ids==i).sum(1)for i in range(24)]).T.astype(float)
    out=[]
    for arm in ['L','C','A','raw']:
        for subset in ['all','edited','clean']:
            pp=[r for r in rows if r['contrast']=='B-'+arm and (subset=='all'or (subset=='clean')==(r['view']=='Clean'))]
            rr=[r for r in pp if arm!='raw' or int(r['available'])]
            def take(name):return np.array([[float(p[name+'_'+i])for i in 'xy']for p in rr])
            m=take('requested')
            add=np.eye(24)[[bins[p['state']]for p in rr]].T
            for name in ['entered','command','wrist','direct','xy']:
                y=take(name)
                agg=np.stack([(m*m).sum(1),(m*y).sum(1),(y*y).sum(1),np.linalg.norm(m,axis=1),np.linalg.norm(y,axis=1),np.ones(len(m))],axis=-1)
                def stats(z):
                    den,dot,e2,l0,l1,n=z.T
                    return np.stack([dot/den,(e2/den)**.5,l0/n,l1/n],axis=-1)
                vals=stats(agg.sum(0))
                rep=stats(weights@(add@agg))
                assert np.isfinite(rep).all()
                qs=np.quantile(rep,[.025,.975],axis=0)
                row=dict(contrast='B-'+arm,view=subset,stage=name,available=sum(int(p['available'])for p in pp),n=len(rr),total=len(pp))
                for i,stat in enumerate(('projection','rms_ratio','requested_mm','realized_mm')):
                    row[stat]=vals[i];row[stat+'_lo'],row[stat+'_hi']=qs[:,i]
                out.append(row)
    return out
if __name__=='__main__':
    import joint as j
    j.check()
    for name in ['all_checks','local_check']:j.confirm(name+'.json')
    v=make()
    j.table('axes.csv',v)
    j.table('transmission.csv',summarize(v))
    j.put('transmission.json',dict(job=j.job(),files=j.keys(['axes.py','axes_plan.md','all_checks.json','local_check.json','axes.csv','transmission.csv'])))
    print('PASS paired physical transmission',len(v))
