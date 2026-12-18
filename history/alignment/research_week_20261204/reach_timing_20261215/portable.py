"""Recompute locked warning and replay diagnostics. Requires Python 3 and NumPy only."""
import io,sys,hashlib,json,zipfile,csv
from collections import defaultdict
from pathlib import Path
import numpy as np
def sha(b):return hashlib.sha256(b).hexdigest()
def same(a,b):np.testing.assert_allclose(a,b,atol=2e-8,rtol=0)
def draws(groups):
    size=len(groups)//6
    assert size in (2,4) and all(len(set(t for t,h in groups[i:i+size]))==1 for i in range(0,len(groups),size))
    v=np.random.default_rng(121516).integers(size,size=(20000,6,size))+np.arange(6)[None,:,None]*size
    mat=np.zeros([20000,len(groups)],dtype=int)
    np.add.at(mat,(np.arange(20000)[:,None],v.reshape(20000,-1)),1)
    return mat
def check(read):
    def tab(name):return list(csv.DictReader(io.StringIO(read(name+'.csv').decode())))
    def meta(name):return json.loads(read(name+'.json'))
    def dat(name):
        with np.load(io.BytesIO(read(name+'.npz')),allow_pickle=False)as archive:return dict(archive)
    E=dat('evidence');ctrl=meta('frozen');rule=meta('route_lock')['tasks'];fold=tab('route_crossfit')
    train=set(ctrl['train'])
    assert len(train)==186 and train=={int(r['e'])for r in fold} and len(fold)==186
    arms=['Raw','Mean','A','B','Mirror']
    def motor(u,stop):
        def desc(x):
            m=np.mean(x,0)
            return np.hstack([m,np.mean(abs(x),0),np.linalg.norm(m[:2]),np.linalg.norm(m[:3]),np.linalg.norm(m[3:]),np.linalg.norm(x[:,:3],axis=1).mean()])
        d=ctrl['detector']
        for k in range(0,stop//8*8,8):
            assert np.all(u[k:k+8,6]<0)
            a,b,c,e=[desc(v)for v in [u[k-8:k,:6]if k else np.zeros((8,6)),u[k:k+4,:6],u[k+4:k+8,:6],u[k+6:k+8,:6]]]
            scale=np.clip((np.hstack([a,b,c,e,c-a,c-b,e-b])-d['m'])/d['s'],-4,4)
            if np.sum(d['w']*np.r_[1.,scale,scale**2])>=np.log(ctrl['learned']/(1-ctrl['learned'])):return str(k)
        return ''
    library={}
    for q,s in rule.items():
        library[q]=[]
        for j,a in enumerate(arms):
            v=sorted(float(r[a])for r in fold if r['t']==q)
            same(s['limits'][j],v[int(np.ceil(.9*(len(v)-1)))])
        for e in s['ids']:
            p=E[f'e{e}_path'].astype(float);pick=E[f'e{e}_pick']
            u=p-p[0]
            length=np.r_[0,np.linalg.norm(np.diff(u,axis=0),axis=1).cumsum()]
            slot=((pick-p[-1,:2])**2).sum(1).argmin()
            library[q].append((slot,u,length/length[-1]))
    def scores(q,c,y):
        p=E[c+'_p'];s=E[y+'_y'][:,::2];m=E['mean'+q]
        slots=np.stack([m,m,s[0],s[1],2*m-s[1]])
        if len(p)==1:return np.zeros((0,5))
        paths=[]
        for slot,u,v in library[q]:
            signal=u+p[0]
            d=slots[:,slot]-signal[-1,:2]
            d[0]=0
            h=signal[None,:,:]+v[None,:,None]*np.pad(d,((0,0),(0,1)))[:,None,:]
            paths.append(np.min(((h[None,:,:,:]-p[1:,None,None,:])**2).sum(-1),-1))
        return np.sqrt(np.sort(paths,axis=0)[2])*1000
    visited={};sigs={};names={};nd=0;counts=0;boot=0
    for panel,source in [(1,'route'),(2,'second')]:
        obs=tab(source+'_cases');alerts=tab('route_alerts'if panel==1 else 'second_alarms')
        frames=defaultdict(list)
        for z in tab(source+'_steps'):frames[z['case']].append(z)
        for r in obs:
            c=r['case'];q=r['task'];u=E[c+'_u']
            ids=np.flatnonzero(u[:,6]>0);stop=int(ids[0])if len(ids)else len(u)
            assert c not in names and (not c.isdecimal()or int(c)not in train)
            names[c]=r
            assert motor(u,stop)==r['motor']
            score=scores(q,c,c);n=len(score)
            assert n==int(r['open_packets'])==min(rule[q]['horizon']//8,max(0,stop//8-1))==len(frames[c])
            assert [int(x['step'])for x in frames[c]]==list(range(8,8*n+1,8))
            if n:same(score,[[float(x[v])for v in arms]for x in frames[c]])
            nd+=n*5
            for j,v in enumerate(arms):
                ix=np.flatnonzero(score[:,j]>rule[q]['limits'][j])
                assert r[v]==(str(8*(ix[0]+1))if len(ix)else'')
            sigs[c,c]=score/rule[q]['limits']
        tags={(int(r['task']),r['initial'])for r in alerts}
        assert not tags.intersection(visited);visited.update(dict.fromkeys(tags))
        tags=sorted(tags);w=draws(tags)
        out={(v['group'],v['arm']):v for v in tab(source+'_scores')}
        def keep(group,r):
            return group in ('All',r['group']) or group=='Edits'and r['group']in ['Background Textures','Light Conditions']or group=='All edits'and r['group']!='Clean'
        contrast={}
        for (g,m),o in out.items():
            nums=np.zeros((len(tags),4))
            for r in alerts:
                assert names[r['case']]['initial']==r['initial']
                if not keep(g,r):continue
                if m!='v496':assert r[m]==names[r['case']][m]
                y=int(r['failure']);alarm=int(bool(r[m]))
                nums[tags.index((int(r['task']),r['initial']))]+=[alarm*y,y,alarm*(1-y),1-y]
            hits,n,fp,p=nums.sum(0)
            same([hits,n,fp,p],[int(o[k])for k in ['hits','failures','false_alarm','successes']])
            if n*p:
                same(.5*(hits/n+1-fp/p),float(o['ba']))
                b=w@nums;b=b[(b[:,1]>0)&(b[:,3]>0)]
                contrast[g,m]=.5*(b[:,0]/b[:,1]+1-b[:,2]/b[:,3])
            else:assert not o['ba']
            counts+=1
        for row in tab(source+'_pairs'):
            g=row['group'];m=row['contrast'][2:]
            delta=100*(contrast[g,'B']-contrast[g,m])
            assert len(delta)==int(row['valid'])
            same(np.quantile(delta,[.025,.975]),[float(row[z])for z in ['lo','hi']]);boot+=1
    assert len(names)==198 and nd==6050 and len(visited)==36
    for split in ('valid','native'):
        for r in tab(split+'_episodes'):
            c=r['case'];k=r['learned'];assert names[c]['motor']==k
            cl=np.flatnonzero(E[c+'_u'][:,6]>0)
            if len(cl):
                assert int(cl[0])==int(r['cl'])
                assert r['learned_mark']==('exact'if k and int(cl[0])-int(k)<16 else 'early'if k else 'miss')
            else:assert not k and not r['cl']
    exchange=tab('exchange')
    for a in exchange:
        c=a['case'];d=a['clean'];q=a['task'];j=arms.index(a['arm'])
        assert names[c]['initial']==names[d]['initial']==a['initial']and names[d]['group']=='Clean'
        for x,y,tag in [(d,d,'cc'),(d,c,'ce'),(c,d,'ec'),(c,c,'ee')]:
            if (x,y)not in sigs:sigs[x,y]=scores(q,x,y)/rule[q]['limits']
            n=min(len(sigs[c,c]),len(sigs[d,d]))
            S=sigs[x,y][:n if a['scope']=='shared'else None,j]
            same(max([0,*S]),float(a[tag]))
        cc,ce,ec,ee=[float(a[z])for z in ['cc','ce','ec','ee']]
        same([(ee+ec-cc-ce)/2,(ee+ce-cc-ec)/2],[float(a[z])for z in ['path','site']])
    assert len(exchange)==480
    for a in tab('exchange_means'):
        g=[r for r in exchange if all(r[k]==a[k]for k in ['arm','scope','panel'])and keep(a['group'],r)]
        same([np.mean([float(x[k])for x in g])for k in ('path','site')],[float(a[k])for k in ('path','site')])
        for col,k in [('ec','swap_site'),('ce','swap_path')]:
            assert sum((float(x[col])>1)!=(float(x['ee'])>1)for x in g)==int(a[k])
    points={};scoring={r['case']:r for r in tab('scoring_only')};record={r['case']:r for r in tab('movement')}
    for i in range(8):points.update({k:v for k,v in dat('phys'+str(i)).items()if k!='meta'})
    assert len(points)==160 and len(record)==69 and len(scoring)==32
    for r in meta('motion')['cases']:
        c=r['case'];reference=scoring[c];p=points[c+'_N'];k=int(names[c]['motor'])
        assert sha(p.tobytes())==reference['native_prefix']and np.array_equal(p,E[c+'_exact'])
        target=np.array([float(reference[z])for z in ['ref_x','ref_y']]);d=np.linalg.norm(p[-1,:2]-target)
        assert k==r['k'] and len(p)==r['stop']+1
        for m,h in r['arms'].items():
            t=k+8*int(m.endswith('_later'));sig=points[c+'_'+m];cmd=E[c+'_u'][:r['stop']].copy()
            cmd[t:t+8,:2]+=np.array(r['inc'])['AB'.index(m[0])]
            assert np.array_equal(sig[:t+1],p[:t+1])and sha(cmd.tobytes())==h['cmd']and h['clip']==0
            same([1000*np.linalg.norm(sig[-1,:2]-p[-1,:2]),1000*(d-np.linalg.norm(sig[-1,:2]-target))],[float(record[c][m+'_'+x])for x in ['shift','gain']])
    keys=sorted({(int(r['task']),r['initial'])for r in tab('native_episodes')})
    vals=np.zeros((24,5))
    for c,r in record.items():
        a,b,d=[float(r[arm+'_now_'+x])-float(r[arm+'_later_'+x])for arm,x in [('A','gain'),('B','gain'),('B','shift')]]
        if c not in scoring:assert not a and not b and not d
        same([a,b,d,b-a],[float(r[k])for k in ['A_gain','B_gain','B_shift','interaction']])
        vals[keys.index((int(r['task']),r['initial']))]+=[1,a,b,d,b-a]
    obs=vals.sum(0);block=draws(keys)@vals
    for i,x in enumerate(['A_gain','B_gain','B_shift','interaction'],1):
        r=next(r for r in tab('effects')if r['group']=='All'and r['denominator']=='closes'and r['stat']==x)
        same(np.r_[obs[i]/obs[0],np.quantile(block[:,i]/block[:,0],[.025,.975])],[float(r[x])for x in ['mean','lo','hi']])
    return dict(histories=len(names),distances=nd,scores=counts,detector_intervals=boot,physical_intervals=4,exchanges=len(exchange),replays=len(points))
def verify(path):
    with zipfile.ZipFile(path)as z:
        raw=z.read('SHA256SUMS')
        files={n:h for h,n in (r.split('  ',1)for r in raw.decode().splitlines())}
        assert len(z.namelist())==len(files)+1 and all(sha(z.read(k))==v for k,v in files.items())
        return dict(manifest=sha(raw),members=len(files),**check(z.read))
if __name__=='__main__':
    if len(sys.argv)==2:print('PASS',verify(sys.argv[1]))
    else:print('PASS',check(lambda n:Path(__file__).with_name(n).read_bytes()))