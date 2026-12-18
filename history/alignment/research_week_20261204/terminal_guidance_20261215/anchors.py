"""Exploratory transmission of location differences in paired physical continuations."""
import csv,hashlib,io,json,struct
from pathlib import Path
from collections import defaultdict
import numpy as np
ROOT=Path(__file__).resolve().parent
def rows(n):return list(csv.DictReader(io.StringIO((ROOT/n).read_text())))
def streams(tag,prefix=""):
    with (ROOT/f'{prefix}actions_{tag}.bin').open('rb')as f:
        while True:
            p=f.read(8)
            if not p:break
            n,=struct.unpack('>Q',p)
            dig=f.read(32);b=f.read(n)
            assert len(b)==n and hashlib.sha256(b).digest()==dig
            with np.load(io.BytesIO(b),allow_pickle=False)as z:yield json.loads(z['meta'].tobytes()),z['cmd']
from test_pilot import compare
from rebuild import tocmd
def make(partial=False):
    prior={r['case']:r for r in rows('third_all_pairs.csv')}
    now={r['case']:r for r in rows('all_pairs.csv')} if not partial else prior
    assert set(prior)==set(now) and len(prior)==72
    h=np.cumsum(json.loads((ROOT/'calibration.json').read_text())['w'])[::-1]*1000.
    last={}
    for tag in ['pilot',*map(str,range(12))]:
        for v,x in streams(tag,'third_'):
            c,a=v['case'],v['arm']
            assert (c,a) not in last and prior[c][a]==str(int(v['success']))
            last[c,a]=(v,x)
    assert len(last)==288
    out=[];eq=np.testing.assert_array_equal
    with np.load(ROOT/'reference.npz',allow_pickle=False)as ref:
        for tag in ['pilot',*map(str,range(71))]:
            if partial and not (ROOT/f'done_{tag}.json').exists():continue
            cur={v['arm']:(v,x)for v,x in streams(tag)}
            assert len(cur)==4
            c=cur['B'][0]['case'];p=prior[c];q=now[c]
            for key in ['first_k','view','task','state','N','clock']:assert p[key]==q[key]
            native=ref[c+'_commands'];w=ref[c+'_wrist']
            k=int(p['first_k']) if p['first_k']else None
            m={}
            for a in 'ALCB':
                old=last[c,a];new=cur[a]
                for stage,(v,x)in enumerate([old,new],3):
                    assert c==v['case'] and v['initial']==p['state'] and v['geometry']==cur['B'][0]['geometry']
                    if k is None:
                        eq(native,x);eq(w,v['wrist'])
                        assert int(v['success'])==int(p['N'])
                        continue
                    assert min(len(x),len(native))>=k+8
                    eq(native[:k],x[:k]);eq(w[:k+1],v['wrist'][:k+1])
                    b=v['packets'][k//8];base=cur['B'][0]['packets'][k//8]
                    for key in ['p','raw','proposal','seed']:assert b[key]==base[key]
                    eq(tocmd(b['raw']),native[k:k+8])
                    compare(old[0]['packets'][k//8],b)
                    req=h@np.array(b['requested'])
                    action=h@(x[k:k+8,:2]-native[k:k+8,:2])
                    wrist=1000*(np.array(v['wrist'])[k+8,:2]-w[k+8,:2])
                    m[stage,a]=np.array([req,action,wrist])
            for arm in 'LCAN':
                r=dict(case=c,task=p['task'],state=p['state'],view=p['view'],contrast='B-'+arm,available=int(k is not None),k=k)
                i,j=[m.get((t,'B'),np.zeros((3,2)))-m.get((t,arm),np.zeros((3,2)))for t in (3,4)]
                eq(i[0],j[0])
                for name,v in zip(('requested','third_command','third_wrist','fourth_command','fourth_wrist','change_command','change_wrist'),[*i,*j[1:],*(j-i)[1:]]):
                    for ch,x in zip('xy',v):r[name+'_'+ch]=x
                out.append(r)
    assert len(set(r['case']for r in out))*4==len(out)
    return out
def summarize(rows):
    starts=sorted({(int(x['task']),x['state'])for x in rows})
    assert len(starts)==24 and len(set(t for t,s in starts))==6
    bins={s:i for i,(t,s)in enumerate(starts)}
    assert len(bins)==24
    rng=np.random.default_rng(15122409)
    ids=(rng.integers(4,size=(20000,6,4))+np.arange(6)[None,:,None]*4).reshape(20000,24)
    weights=np.array([(ids==i).sum(1)for i in range(24)]).T.astype(float)
    out=[]
    for arm in 'LCAN':
        for subset in ['all','edited','clean']:
            pp=[r for r in rows if r['contrast']=='B-'+arm and (subset=='all'or (subset=='clean')==(r['view']=='Clean'))]
            rr=pp
            def take(name):return np.array([[float(p[name+'_'+i])for i in 'xy']for p in rr])
            m=take('requested')
            add=np.eye(24)[[bins[p['state']]for p in rr]].T
            for name in ['third_command','third_wrist','fourth_command','fourth_wrist','change_command','change_wrist']:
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
    j.check();j.confirm('previous.json')
    test=j.sys.argv[1:]==['test']
    if not test:j.confirm('results.json')
    r=make(test);print('PASS shared prefixes',len(r)//4)
    if not test:
        assert len(r)==288
        j.table('anchors.csv',r)
        j.table('transmission.csv',summarize(r))
        j.put('mechanism.json',dict(job=j.job(),files=j.keys(['anchors.py','anchors.csv','previous.json','test_pilot.py','transmission.csv','results.json'])))
