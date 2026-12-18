from mbase import *
contrasts={'B-L':{'B':1,'L':-1},'B-C':{'B':1,'C':-1},'B-A':{'B':1,'A':-1},'L-A':{'L':1,'A':-1}}
extra={'B0-L0':{'B0':1,'L0':-1},'B0-A0':{'B0':1,'A0':-1},'A-A0':{'A':1,'A0':-1},'B-B0':{'B':1,'B0':-1},'change_BL':{'B':1,'L':-1,'B0':-1,'L0':1},'change_BA':{'B':1,'A':-1,'B0':-1,'A0':1}}
def calc(panel):
    custom=panel==0;src='custom'if custom else 'plus'
    raw=[r for r in data(src+'_paired.csv')if int(r['panel'])==panel]
    assert len(raw)==[3072,72,84][panel]
    names=['A','L','C','B']+(['A0','L0','B0']if custom else [])
    tests={**contrasts,**(extra if custom else {})}
    factor=np.array([[v.get(k,0)for v in tests.values()]for k in names])
    for x in raw:
        if not custom:x['view']=dict(zip([*CATS,'Sensor Noise'],['clean','texture','light','sensor']))[x['view']]
        x['unit']=int(x['block'])if custom else (int(x['t']),x['initial'])
    keys=sorted({r['unit']for r in raw})
    n=len(keys);assert n==[64,24,12][panel]
    rng=np.random.default_rng(15122652+int(not custom))
    if custom:idx=rng.integers(0,64,size=(20000,64))
    else:
        v=n//6
        idx=(rng.integers(0,v,size=(20000,6,v))+np.arange(6)[None,:,None]*v).reshape(20000,n)
    freq=np.zeros((20000,n),np.int32);np.add.at(freq,(np.arange(20000)[:,None],idx),1)
    cats=['texture','light']+(['sensor']if panel!=1 else [])
    assort={'edited':cats[:(3 if custom else 2)],'clean':['clean'],**{a:[a]for a in cats}}
    if panel==2:assort['all_edits']=cats
    storage={};counts=[];disp=[];switch=[];points=[]
    for tag,subset in assort.items():
        pick=[r for r in raw if r['view']in subset]
        samples=np.array([[int(r[a])for a in names]for r in pick])
        task=np.array([int(r['t'])for r in pick])
        key=np.array([keys.index(r['unit'])for r in pick])
        assert set(np.bincount(task)[list(T)])=={len(pick)//6}
        assert set(np.bincount(key))=={len(pick)//n}
        x=samples@factor
        unit=np.stack([x[key==j].mean(0)for j in range(n)])
        taskav=np.stack([x[task==t].mean(0)for t in T])
        for t in ['all',*T]:
            vals=samples if t=='all'else samples[task==t]
            counts.append(dict(panel=panel,scope=tag,task=t,n=len(vals),**{a:int(vals[:,i].sum())for i,a in enumerate(names)}))
        for r,v in zip(pick,x):
            if tag in ('clean','light','texture','sensor'):
                for j,label in enumerate(tests):
                    if label in contrasts and v[j]!=0:switch.append(dict(panel=panel,case=r['case'],scope=tag,task=r['t'],physical=r['initial'],contrast=label,change=int(v[j])))
        storage[tag]=unit,taskav,x
    er,et,ex=storage['edited'];cr,ct,cx=storage['clean']
    storage['extra']=er-cr,et-ct,None
    for tag,(unit,taskav,x)in storage.items():
        mu=unit.mean(0)*100
        np.testing.assert_allclose(mu,taskav.mean(0)*100,atol=1e-9)
        lo,hi=np.quantile(freq@unit*(100/n),[.025,.975],axis=0)
        for i,k in enumerate(tests):
            leave=(taskav[:,i].sum()-taskav[:,i])*20
            wins=losses=''
            if len(tests[k])==2 and x is not None:
                wins=int((x[:,i]>0).sum());losses=int((x[:,i]<0).sum())
                assert wins-losses==x[:,i].sum()
            disp.append(dict(panel=panel,scope=tag,pair=k,pp=mu[i],lo=lo[i],hi=hi[i],wins=wins,losses=losses,omit_min=leave.min(),omit_max=leave.max(),tasks_pos=int((taskav[:,i]>1e-12).sum()),tasks_neg=int((taskav[:,i]<-1e-12).sum()),positive_units=int((unit[:,i]>1e-12).sum()),units=n))
            for j,t in enumerate(T):points.append(dict(panel=panel,scope=tag,pair=k,task=t,task_pp=100*taskav[j,i],omit_task_pp=leave[j]))
    return counts,disp,switch,points
def assess(src):
    check();m=verify(src+'_audit.json')
    panels=[0]if src=='custom'else[1,2]
    out=[calc(panel)for panel in panels]
    dest=[]
    for i,a in enumerate(['counts','contrasts','changes','tasks']):
        d=[r for b in out for r in b[i]]
        path=src+'_'+a+'.csv';table(path,d);dest.append(path)
        for r in d:
            if i==0 and r['task']=='all'and r['scope'] in ['clean','edited','all_edits']:print(r)
            if i==1 and r['scope']in ['edited','extra'] and r['pair']in contrasts:print(*(r[k]for k in ['panel','scope','pair']),*[round(r[k],2)for k in ['pp','lo','hi']])
    put(src+'_statistics.json',dict(job=job(),files=local(Path(__file__).name,src+'_audit.json',*dest)))
    print('PASS',src)
if __name__=='__main__':assess(sys.argv[1])