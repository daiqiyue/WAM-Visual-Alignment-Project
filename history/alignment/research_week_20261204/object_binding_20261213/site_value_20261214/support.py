"""Numerical conventions, manifests and table access. No simulator or network."""
from pathlib import Path
import os,sys,zipfile,hashlib,gzip,io,csv,json
import numpy as np
from functools import lru_cache
D=Path(__file__).resolve().parent
T=(0,1,4,5,6,7)
V=('clean','light','texture','sensor')
def sha(p):
    h=hashlib.sha256()
    with (D/p).open('rb')as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def read(p):
    x=(D/p).read_bytes()
    return json.loads(gzip.decompress(x) if str(p).endswith('.gz') else x)
def encode(v):
    if isinstance(v,np.ndarray):return v.tolist()
    if isinstance(v,np.generic):return v.item()
    raise TypeError(type(v))
def dump(v):return json.dumps(v,allow_nan=False,default=encode,ensure_ascii=False,separators=(',',':')).encode()
def store(p,b):
    if (D/p).exists():
        assert (D/p).read_bytes()==b,p
    else:
        with (D/p).open('xb')as h:h.write(b)
def save(p,v):
    x=dump(v)
    store(p,gzip.compress(x,mtime=0) if str(p).endswith('.gz') else x)
def table(p,rows):
    x=io.StringIO()
    wr=csv.DictWriter(x,list(rows[0]),lineterminator='\n')
    wr.writeheader();wr.writerows(rows)
    data=x.getvalue().encode()
    store(p,gzip.compress(data,mtime=0)if p.endswith('.gz')else data)
def unfold(b):
    with np.load(io.BytesIO(b),allow_pickle=False)as z:
        return z['grid'],z['pose'],str(z['image'])
def rows(p):
    with (gzip.open(D/p,'rt')if p.endswith('.gz')else open(D/p))as f:return list(csv.DictReader(f))
def check(lock):
    for k,v in read(lock).items():
        if k.startswith('portable/'):continue
        assert sha(k)==v,k
def pin(name,files):
    save(name,{k:sha(k)for k in files})
    print('pinned',name,sha(name))
def cpu():
    assert not sys.flags.optimize and os.environ['SLURM_JOB_ID'] and not os.environ.get('CUDA_VISIBLE_DEVICES')
def signs(m):
    return (np.arange(1<<m)[:,None]>>np.arange(m)&1)*2-1
def choose(a):
    vals=signs(len(a))@a
    return min(np.flatnonzero(vals>=max(vals)-1e-12).tolist(),key=lambda k:(k.bit_count(),k))
def weights(data):
    from collections import Counter
    c=Counter(r['t']for r in data)
    return np.array([1./len(c)/c[r['t']]for r in data])
def report(arrays,seed=14122651):
    # t,episode,key1,... with one vector per episode or physical start
    rng=np.random.default_rng(seed);keys=list(arrays[0])[2:]
    assert len(set((r['t'],r['e'])for r in arrays))==len(arrays)
    assert all(list(r)[2:]==keys for r in arrays)
    boot=0;means=[];nn=[]
    for t in T:
        sub=sorted([r for r in arrays if r['t']==t],key=lambda r:r['e'])
        z=np.array([[r[k]for k in keys]for r in sub],float)
        assert len(z)>0 and np.isfinite(z).all()
        means.append(z.mean(0))
        n=len(z);nn.append(n);draw=rng.integers(n,size=(20000,n))
        counts=np.zeros((20000,n))
        np.add.at(counts,(np.arange(20000)[:,None],draw),1)
        boot+=counts@z/(n*6)
    low,high=np.quantile(boot,[.025,.975],axis=0)
    m=np.stack(means)
    return dict(units=nn,results={k:dict(mean=float(m[:,i].mean()),lo=float(low[i]),hi=float(high[i]),by=m[:,i],omit=(m[:,i].sum()-m[:,i])/5)for i,k in enumerate(keys)})
def reduce(rs,keys):
    from collections import defaultdict
    cells=defaultdict(list)
    for r in rs:cells[(r['t'],r['e'])].append([r[k]for k in keys])
    return [dict(t=t,e=e,**dict(zip(keys,np.mean(v,axis=0))))for (t,e),v in cells.items()]

