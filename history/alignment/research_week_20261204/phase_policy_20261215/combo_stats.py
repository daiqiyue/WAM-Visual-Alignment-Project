from mverify import *
def audit():
    check();input_files=verify('combo_plan.json')
    q=verify('combo_lock.json');seal=code('combo_lock.json')
    assert verify('combo_tech.json')['m']==72
    from predict import feature,output
    v=ar('combo_policy.npz');sites=ar('combo_vision.npz');f=ar('combo_input.npz')
    cam=old.read('camera.json')
    models={};layers={}
    for t in T:
        ids=[set(input_files['episodes'][a+str(t)])for a in 'fuv']
        assert ids[0]==set(cam[str(t)]['train'])==ids[1]|ids[2] and not ids[1]&ids[2] and not set(cam[str(t)]['val'])&ids[0]
        for tag in 'fuv':
            h=tag+str(t)
            models[h]={k[3:]:x for k,x in v.items()if k[:3]==h+'_'}
            layers[h]={k[3:]:x for k,x in sites.items()if k[:3]==h+'_'}
    names={};result={};to_check=set()
    for i,r in enumerate(q['cases']):
        name=r['id'];k=r['fit']+str(r['t']);t=r['t'];sel=models[k];m=layers[k]
        assert name not in names
        names[name]=r
        assert r['block']==r['seed']%1000 and r['block']==(i//6)%64 and t==T[i//384]
        assert r['fit']=='fuv'[i%3]and r['view']==('clean','joint')[i//3%2]
        g=f['grids'][i//6,i//3%2]
        x=feature(g,np.array(r['pose']),cam[str(t)]['camera'],m['sites'])
        y=output(m,x[None])[0];np.testing.assert_allclose(y,f['xy'][i],rtol=0,atol=1e-12)
        np.testing.assert_allclose(arms_of(y,sel['mean']),r['offset'],rtol=0,atol=1e-12)
        for a in 'ALCB':to_check.add((name,a))
        result[name]=dict(case=name,t=t,seed=r['seed'],initial=r['initial'][0],fit=r['fit'],block=r['block'],view=r['view'])
    assert len(to_check)==9216
    files=['combo_tech.npz']+[f'combo_run{j:02d}.npz'for j in range(16)]
    errors=[];tapes=[];jobs=[];steps=0
    for file in files:
        z=ar(file);metadata=json.loads(z['meta'].tobytes())
        assert metadata['lock']==seal;jobs.append(metadata['job'])
        idx=0
        for row in metadata['rows']:
            name=row['id'];r=names[name];a=row['arm'];t=r['t'];n=row['n'];h=r['fit']+str(t);sel=models[h]
            to_check.remove((name,a))
            assert t==row['task']and row['initial']==r['initial'][0]and n<=row['cap']==len(sel['act'])
            assert n==row['cap']or row['hit']or row['done']
            assert len(row['final'])==2+(t==6) and all(row['final'])==bool(row['hit'])
            p=z['p'][idx:idx+n];u=z['u'][idx:idx+n]
            assert digest(p)==row['pose'] and digest(u)==row['cmd']
            np.testing.assert_array_equal(p[0],r['pose'])
            d=np.array(r['offset']['ALCB'.index(a)])
            expected,path,clipped=apply(sel,d,p)
            np.testing.assert_array_equal(u[:,6],sel['act'][:n,6])
            error=float(np.abs(expected-u).max())
            assert error<1e-10
            errors.append(error)
            result[name].update({a:row['hit'],a+'_steps':n,a+'_goals':''.join(map(str,row['final']))})
            tapes.append(dict(case=name,arm=a,file=file,offset=idx,n=n,clips=clipped,cmd=row['cmd'],wrist=row['pose'],finish=row['terminal']))
            idx+=n;steps+=n
        assert idx==len(z['p'])==len(z['u'])
    assert not to_check and len(set(jobs))==len(files)
    assert len({r['initial']for r in result.values()})==384
    table('combo_paired.csv',list(result.values()));table('combo_tapes.csv',tapes)
    put('combo_audit.json',dict(job=job(),steps=steps,worst=max(errors),executions=len(errors),children=jobs,files=local('combo_plan.json','combo_lock.json','combo_paired.csv','combo_tapes.csv','mverify.py',Path(__file__).name,*files)))
    print('PASS fresh',steps,max(errors))
def stats():
    from phase_stats import contrasts
    check();verify('combo_audit.json')
    rows0=data('combo_paired.csv');keys='ALCB'
    a=np.array([[int(r[k])for k in keys]for r in rows0]).reshape(6,64,2,3,4)
    factor=np.array([[v.get(k,0)for v in contrasts.values()]for k in keys])
    draws=np.random.default_rng(15122654).integers(64,size=(20000,64))
    freq=np.zeros((20000,64),np.int32);np.add.at(freq,(np.arange(20000)[:,None],draws),1)
    samples=[];deltas=[];tasks=[];cases=[];blocks=[]
    for label,ix in [('full',[0]),('half1',[1]),('half2',[2]),('halves',[1,2])]:
        x=a[:,:,:,ix,:].astype(float)
        for group,v in [('clean',x[:,:,0]),('joint',x[:,:,1]),('extra',x[:,:,1]-x[:,:,0])]:
            y=v@factor
            means=y.mean((0,2))
            lo,hi=np.quantile(freq@means*100/64,[.025,.975],axis=0)
            p_task=100*y.mean((1,2))
            if group!='extra':
                for t in ['all',*T]:
                    obs=v.reshape(-1,4)if t=='all'else v[T.index(t)].reshape(-1,4)
                    samples.append(dict(fit=label,group=group,task=t,n=len(obs),**dict(zip(keys,obs.sum(0).astype(int).tolist()))))
            for i,c in enumerate(contrasts):
                obs=y[:,:,:,i];leave=(p_task[:,i].sum()-p_task[:,i])/5
                wins=losses=''
                if group!='extra':
                    wins=int((obs>0).sum());losses=int((obs<0).sum())
                    assert wins-losses==obs.sum()
                deltas.append(dict(fit=label,group=group,contrast=c,pp=100*obs.mean(),lo=lo[i],hi=hi[i],wins=wins,losses=losses,leave_min=leave.min(),leave_max=leave.max(),n_pos=int((p_task[:,i]>0).sum()),n_neg=int((p_task[:,i]<0).sum())))
                for j,t in enumerate(T):tasks.append(dict(fit=label,group=group,contrast=c,task=t,pp=p_task[j,i],omit=leave[j]))
                for j in range(64):blocks.append(dict(fit=label,group=group,contrast=c,block=j,pp=means[j,i]*100))
    for r in deltas:
        if r['contrast']=='B-L'or r['fit']=='halves':print(r['fit'],r['group'],r['contrast'],*[round(r[z],2)for z in ['pp','lo','hi']])
    dest=[]
    for k,vals in [('counts',samples),('contrasts',deltas),('tasks',tasks),('blocks',blocks)]:
        dest.append('combo_'+k+'.csv');table(dest[-1],vals)
    put('combo_statistics.json',dict(job=job(),files=local('combo_audit.json',Path(__file__).name,'phase_stats.py',*dest)))
    print('PASS statistics')
if __name__=='__main__':
    audit();stats()