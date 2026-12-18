"""Finite-panel paired contrasts. Order is task, reset, fold, appearance, readout, metric."""
import json,csv,numpy as np,os,gzip,hashlib,io,itertools
from pathlib import Path
from functools import lru_cache
D=Path(__file__).resolve().parent
T=(0,1,4,5,6,7);N=128
A=('equal','continuous','kernel')
V=('clean','light','texture','sensor','edited','edited_minus_clean')
PAIRS=((1,2),)
def read(n):
    b=(D/n).read_bytes()
    return json.loads(gzip.decompress(b) if n.endswith('.gz')else b)
def hashfile(n):
    h=hashlib.sha256()
    with (D/n).open('rb')as fin:
        for v in iter(lambda:fin.read(1048576),b''):h.update(v)
    return h.hexdigest()
def store(n,b):
    if (D/n).exists():assert (D/n).read_bytes()==b,n
    else:
        with (D/n).open('xb')as f:f.write(b)
def put(n,d):
    b=json.dumps(d,separators=(',',':'),ensure_ascii=False,allow_nan=False,default=lambda x:x.tolist()).encode()
    store(n,gzip.compress(b,mtime=0)if n.endswith('.gz')else b)
def table(n,rs):
    b=io.StringIO()
    out=csv.DictWriter(b,fieldnames=list(rs[0]),lineterminator='\n')
    out.writeheader();out.writerows(rs)
    data=b.getvalue().encode()
    store(n,gzip.compress(data,mtime=0) if n.endswith('.gz')else data)
def rows(n):
    with (gzip.open(D/n,'rt')if n.endswith('.gz')else open(D/n))as h:return list(csv.DictReader(h))
def cpu(): assert not os.environ.get('CUDA_VISIBLE_DEVICES') and os.environ.get('SLURM_JOB_ID') and __debug__
def extended(x):
    u=x[:,:,:,1:].mean(3,keepdims=True)
    return np.concatenate((x,u,u-x[:,:,:,:1]),axis=3)
@lru_cache
def resampling():
    rng=np.random.default_rng(15122695)
    draw=rng.integers(32,size=(20000,32))
    counts=np.zeros((20000,32))
    np.add.at(counts,(np.arange(20000)[:,None],draw),1.)
    assert np.all(counts.sum(1)==32)
    return np.tile(np.repeat(counts,4,axis=1),(1,6))/768
@lru_cache
def tasks():
    return np.array(list(itertools.product(range(6),repeat=6)))
def intervals(v):
    arr=np.asarray(v,float)
    assert arr.shape[:2]==(6,N)and np.isfinite(arr).all()
    mid=arr.mean((0,1))
    x=arr.reshape(768,-1)
    draws=resampling()@x
    lo,hi=np.quantile(draws,[.025,.975],axis=0).reshape((2,)+mid.shape)
    return mid,lo,hi
def by_arm(x,names,prefix):
    z=np.array(x,dtype='float64')
    assert z.shape==(6,128,2,4,3,len(names))and np.isfinite(z).all()
    ext=extended(z);u=ext.mean(2)
    pt,lo,hi=intervals(u)
    bytask=ext.mean((1,2));fold=ext.mean((0,1))
    stats=[];compare=[];tab=[];spl=[]
    for a,b in PAIRS:
        cf=u[:,:,:,a]-u[:,:,:,b]
        avg,l,h=intervals(cf)
        for j,v in enumerate(V):
            for f,k in enumerate(names):
                if (a,b)==PAIRS[0]:
                    for m in range(3):
                        stats.append(dict(part=v,metric=k,model=A[m],mean=pt[j,m,f],lo=lo[j,m,f],hi=hi[j,m,f]))
                    for i,t in enumerate(T):tab.append(dict(t=t,part=v,metric=k,**dict(zip(A,bytask[i,j,:,f]))))
                    for i in range(2):spl.append(dict(fold=i,part=v,metric=k,**dict(zip(A,fold[i,j,:,f]))))
                d=bytask[:,j,a,f]-bytask[:,j,b,f];fd=fold[:,j,a,f]-fold[:,j,b,f]
                left=(d.sum()-d)/5
                low,high=np.quantile(d[tasks()].mean(1),[.025,.975])
                assert abs(avg[j,f]-d.mean())<1e-8
                row=dict(part=v,metric=k,first=A[a],second=A[b],first_mean=pt[j,a,f],second_mean=pt[j,b,f],diff=avg[j,f],lo=l[j,f],hi=h[j,f],
                         omit_min=left.min(),omit_max=left.max(),task_lo=low,task_hi=high,fold0=fd[0],fold1=fd[1],tasks_won=(d>0).sum(),tasks_lost=(d<0).sum())
                if k=='success'and j<5:
                    raw=z[:,:,:,slice(j,j+1)if j<4 else slice(1,None),:,f]
                    y,x0=raw[...,a],raw[...,b];s=cf[:,:,j,f]
                    row.update(n=y.size,ok1=int(y.sum()),ok2=int(x0.sum()),gains=int((y>x0).sum()),losses=int((x0>y).sum()),both=int((y*x0).sum()),neither=int(((1-y)*(1-x0)).sum()),
                               starts_up=int((s>0).sum()),starts_down=int((s<0).sum()),starts_tied=int((s==0).sum()))
                    assert abs(y.sum()-x0.sum()-avg[j,f]*y.size)<1e-7
                compare.append(row)
    table(prefix+'_arm.csv',stats)
    table(prefix+'_task.csv',tab);table(prefix+'_fold.csv',spl)
    extra='n ok1 ok2 gains losses both neither starts_up starts_down starts_tied'.split()
    for r in compare:
        for k in extra:r.setdefault(k,'')
    table(prefix+'_paired.csv',compare)
    return compare
def ordered(inputs,fields):
    lookup={}
    for r in inputs:
        t=int(r['task']);j=int(r['seed'])-1215040000-1000*t
        key=(T.index(t),j,int(r['fold']),V.index(r['view']),A.index(r['arm']))
        assert key not in lookup and 0<=j<128
        lookup[key]=[float(r[k])for k in fields]
    assert set(lookup)==set(np.ndindex(6,128,2,4,3))
    return np.array([lookup[k]for k in sorted(lookup)]).reshape(6,128,2,4,3,len(fields))
