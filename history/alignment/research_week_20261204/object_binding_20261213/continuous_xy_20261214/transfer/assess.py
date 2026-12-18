"""Independent replay of the single extra arm. No simulator and no training."""
from verify import *
from reproduce import infer
import zipfile
from collections import Counter
def positions(cases):
    prior=D if (D/'heads.json.gz').exists() else D.parent/'site_value_20261214'
    for n in ['heads.json.gz','kernel.npz','coefficients.json']:
        assert hashfile(prior/n)==next(v for k,v in read('transfer/lock.json').items() if k.endswith('/'+n))
    h=json.loads(gzip.decompress((prior/'heads.json.gz').read_bytes()))
    cv=json.loads((prior/'coefficients.json').read_text())['cv']
    with np.load(prior/'kernel.npz')as f:km={k:f[k]for k in f}
    sig=read('feature_map.json')['grids'];mx=0.;n=0
    with zipfile.ZipFile(D/'xy_features.zip')as z:
        for t in T:
            items=[r for r in cases if r['t']==t];grids=[];poses=[]
            for r in items:
                name=f"features/{r['seed']}.npz"
                raw=z.read(name)
                assert hashlib.sha256(raw).hexdigest()==sig.pop(name)
                with np.load(io.BytesIO(raw))as g:grids.extend(g['grid'])
                poses.extend([np.array(r['pose'])]*4)
            for f in range(2):
                loc,_=infer(t,f,grids,poses,h,km,np.array(cv[str(t)][0]))
                for i,x in enumerate(loc[1]):
                    ref=items[i//4]['routes'][4*f+i%4]
                    mx=max(mx,float(np.max(np.abs(np.array(ref['xyz'])-x))))
                    n+=1
    assert n==6144 and not sig and mx<1.e-9
    return mx
def assess():
    cpu()
    ready=read('transfer/ready.json');stamp=hashfile('transfer/ready.json')
    assert ready['lock']==hashfile('transfer/lock.json') and ready['proposals']==hashfile('transfer/proposals.json.gz')
    for path,d in read('transfer/lock.json').items():
        if Path(path).parent.name=='transfer':assert hashfile('transfer/'+Path(path).name)==d
    items=read('transfer/proposals.json.gz');base=read('routes.json.gz')
    assert len(items)==len(base)==768
    route={}
    for c,b in zip(items,base):
        assert dict(c,routes=None)==dict(b,routes=None)
        assert len(c['routes'])==8
        for i,x in enumerate(c['routes']):
            eq=b['routes'][3*i]
            assert all(x[h]==eq[h]for h in ['fold','appearance','donor','menu'])
            assert np.array_equal(np.asarray(x['xyz'])[:,2],np.asarray(eq['xyz'])[:,2])
        route[c['seed']]=c
    mx1=positions(items);print('Reproduced all predictions',mx1)
    seen=set();bank,_=sources();traces=[];nrep=ncmd=npos=0;mx=0.;h={}
    for k in range(32):
        path=f'transfer/record{k:02d}.npz'
        data,cmd,poses=loadblock(path);h[path]=hashfile(path)
        assert data['stamp']==stamp and len(data['rows'])==192
        start=i=0
        for row in data['rows']:
            t,s,j=row['t'],row['seed'],row['index'];r=row['run'];c=route[s]
            assert c['t']==t and s%1000%32==k and (s,j)not in seen and 0<=j<8
            seen.add((s,j))
            repeat=(s%1000==0 and j==0)
            assert ('repeat'in row)==repeat
            if repeat:assert r==row['repeat'];nrep+=1
            x=c['routes'][j];d=x['donor'];b=bank[d]
            assert x['arm']=='excluded'and d==r['donor']and x['appearance']==V[j%4]and x['fold']==j//4
            n=r['steps'];m=(n+7)//8
            assert 0<n<=r['cap']==min(len(b['cmd']),520)and (r['hit']or r['done']or n==r['cap'])
            assert len(r['goals'])==2+int(t==6)and r['hit']==int(all(r['goals']))
            act=cmd[start:start+n];obs=poses[i:i+m];start+=n;i+=m
            assert digest(act)==r['cmd'] and r['initial']==c['initial'][0]and np.array_equal(obs[0],c['pose'])
            reg=displacement(d,np.asarray(c['pose']),np.asarray(x['xyz']))
            assert digest(reg)==x['field']==r['field']
            mx=max(mx,float(np.max(abs(commands(b,reg,obs,n)-act))))
            assert mx<1.e-8 and np.array_equal(act[:,6],b['cmd'][:n,6])
            stop='success' if r['hit'] else ('environment_stop'if r['done']and n<r['cap']else 'limit')
            traces.append(dict(task=t,seed=s,fold=j//4,view=V[j%4],arm='excluded',donor=d,success=r['hit'],steps=n,cap=r['cap'],stop=stop,goals=''.join(map(str,r['goals'])),initial=r['initial'],cmd=r['cmd'],field=r['field'],terminal=r['terminal'],job=data['job'],source=path))
        assert len(cmd)==start and len(poses)==i
        ncmd+=start;npos+=i
    assert nrep==6 and len(seen)==6144
    table('transfer/trials.csv.gz',traces)
    score(traces)
    put('transfer/audit.json',dict(trials=len(traces),repeats=nrep,steps=ncmd,packets=npos,max_command_error=mx,max_location_m=mx1,stops=Counter(q['stop']for q in traces),sources=h))
    print('PASS transfer',ncmd,npos,mx,mx1)
def score(traces):
    body=rows('rollouts.csv.gz')
    assert hashfile('rollouts.csv.gz')==read('fresh_replay.json')['results']['rollouts.csv.gz']
    X=np.full((6,128,2,4,4),-1.)
    for a in body+traces:
        t=int(a['task']);s=int(a['seed']);i=s-1201521000-t*1000
        f=int(a['fold']);v=V.index(a['view']);k=(A+('excluded',)).index(a['arm'])
        u=T.index(t),i,f,v,k
        assert 0<=i<128 and X[u]==-1
        X[u]=int(a['success'])
    assert (X>=0).all()and (X<=1).all()
    ext=extended(X);stats=[];tasks=[];per=[]
    for i,m in enumerate(A):
        diff=ext[...,3]-ext[...,i]
        d=diff.mean(2);p,l,h=intervals(d)
        rng=np.random.default_rng(15122673);draws=np.zeros((20000,6))
        for t in range(6):
            ids=rng.integers(128,size=(20000,128))
            for j in range(6):draws[:,j]+=d[t,:,j][ids].mean(1)/6
        np.testing.assert_allclose([l,h],np.quantile(draws,[.025,.975],axis=0),atol=1e-12,rtol=0)
        for j,v in enumerate(V):
            s=dict(part=v,against=m,mean_excluded=ext[:,:,:,j,3].mean(),mean_reference=ext[:,:,:,j,i].mean(),diff=p[j],lo=l[j],hi=h[j],n='',ok='',ref_ok='',gain='',loss='')
            if j<5:
                a=X[:,:,:,1:]if j==4 else X[:,:,:,j:j+1]
                u=a[...,3]-a[...,i];s.update(n=u.size,ok=int(a[...,3].sum()),ref_ok=int(a[...,i].sum()),gain=int((u>0).sum()),loss=int((u<0).sum()))
                assert abs(s['gain']-s['loss']-p[j]*s['n'])<1e-7
                for b,t in enumerate(T):
                    tasks.append(dict(task=t,view=v,against=m,n=u[b].size,ok=int(a[b,...,3].sum()),ref_ok=int(a[b,...,i].sum()),gain=int((u[b]>0).sum()),loss=int((u[b]<0).sum())))
            stats.append(s)
    table('transfer/results.csv',stats);table('transfer/task.csv',tasks)
if __name__=='__main__':assess()
