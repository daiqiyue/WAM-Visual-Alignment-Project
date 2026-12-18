"""Independent replay of the single extra arm. No simulator and no training."""
from verify import *
from reproduce import infer
import zipfile
from collections import Counter
def positions(cases):
    meta=read('library.json')
    old=read('routes.json.gz')
    original={(r['seed'],r['index']):r['original']for r in read('reference_coordinates.json.gz')}
    decisions={(r['seed'],r['index']):r for r in read('projected.json.gz')}
    mx=0.;peak=0.
    for c,d in zip(cases,old):
        for i,x in enumerate(c['routes']):
            k=c['seed'],i
            p=decisions.pop(k)
            a=np.array(p['weight'])
            sites=meta[str(c['t'])]['sites']
            assert a.shape==(len(sites),3) and (a>=0).all() and abs(a.sum(1)-1).max()<1e-12
            e,full,ker=d['routes'][3*i:3*i+3]
            h=np.stack([original.pop(k),e['xyz'],ker['xyz']])
            z=np.array(e['xyz'])
            for ids,u in zip(sites,a):
                z[ids,:2]=sum(t*v[ids,:2]for t,v in zip(u,h))
            mx=max(mx,float(abs(z-np.array(x['xyz'])).max()))
            w,ref,cap=weights(x['donor']);w=w[:cap:8,1:]
            delta=w@((z-np.array(full['xyz']))[:,:2]*1000)
            gap=0.
            for ids in sites:
                gap+=max(2.*np.sum(delta*(w[:,ids]@((z-v)[ids,:2]*1000)))/len(w)for v in h)
            peak=max(peak,gap)
            assert abs(np.square(delta).sum()/len(w)-p['mm2'])<1e-8 and p['field']==x['field']
    assert mx<1.e-9 and peak<1.e-8 and not original and not decisions
    print('Independent full path certificate gap',peak)
    return mx
def assess():
    cpu()
    ready=read('projection/ready.json');stamp=hashfile('projection/ready.json')
    assert ready['lock']==hashfile('projection/lock.json') and ready['proposals']==hashfile('projection/proposals.json.gz')
    for path,d in read('projection/lock.json').items():
        if Path(path).parent.name=='projection':assert hashfile('projection/'+Path(path).name)==d
    items=read('projection/proposals.json.gz');base=read('routes.json.gz')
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
        path=f'projection/record{k:02d}.npz'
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
            assert x['arm']=='projected'and d==r['donor']and x['appearance']==V[j%4]and x['fold']==j//4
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
            traces.append(dict(task=t,seed=s,fold=j//4,view=V[j%4],arm='projected',donor=d,success=r['hit'],steps=n,cap=r['cap'],stop=stop,goals=''.join(map(str,r['goals'])),initial=r['initial'],cmd=r['cmd'],field=r['field'],terminal=r['terminal'],job=data['job'],source=path))
        assert len(cmd)==start and len(poses)==i
        ncmd+=start;npos+=i
    assert nrep==6 and len(seen)==6144
    table('projection/trials.csv.gz',traces)
    score(traces)
    put('projection/audit.json',dict(trials=len(traces),repeats=nrep,steps=ncmd,packets=npos,max_command_error=mx,max_location_m=mx1,stops=Counter(q['stop']for q in traces),sources=h))
    print('PASS projection',ncmd,npos,mx,mx1)
def score(traces):
    body=rows('rollouts.csv.gz')
    assert hashfile('rollouts.csv.gz')==read('fresh_replay.json')['results']['rollouts.csv.gz']
    X=np.full((6,128,2,4,4),-1.)
    for a in body+traces:
        t=int(a['task']);s=int(a['seed']);i=s-1201521000-t*1000
        f=int(a['fold']);v=V.index(a['view']);k=(A+('projected',)).index(a['arm'])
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
            s=dict(part=v,against=m,mean_projected=ext[:,:,:,j,3].mean(),mean_reference=ext[:,:,:,j,i].mean(),diff=p[j],lo=l[j],hi=h[j],n='',ok='',ref_ok='',gain='',loss='')
            if j<5:
                a=X[:,:,:,1:]if j==4 else X[:,:,:,j:j+1]
                u=a[...,3]-a[...,i];s.update(n=u.size,ok=int(a[...,3].sum()),ref_ok=int(a[...,i].sum()),gain=int((u>0).sum()),loss=int((u<0).sum()))
                assert abs(s['gain']-s['loss']-p[j]*s['n'])<1e-7
                for b,t in enumerate(T):
                    tasks.append(dict(task=t,view=v,against=m,n=u[b].size,ok=int(a[b,...,3].sum()),ref_ok=int(a[b,...,i].sum()),gain=int((u[b]>0).sum()),loss=int((u[b]<0).sum())))
            stats.append(s)
    table('projection/results.csv',stats);table('projection/task.csv',tasks)
if __name__=='__main__':assess()
