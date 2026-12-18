from route import *
def run():
    check();m=verify('route_lock.json')
    tr=old.npget('actions.npz');w=old.npget('weights.npz')
    ref=read('named_sites.json')['cases']
    meta=old.read('camera.json');clean=ar0('clean.npz')
    nr={v['case']:v for v in csv0('native_episodes.csv')}
    val={v['case']:v for v in csv0('valid_episodes.csv')}
    panel=read('panel.json')['cases']
    initial=npget('verified_starts.npz')
    table0=[];series=[]
    for t in T:
        cfg=m['tasks'][str(t)];ids=cfg['ids'];lim=np.asarray(cfg['limits'])
        lib,h=reference(ids,tr,t)
        assert h==cfg['horizon']
        mean=model(t,w)['mean']
        def observe(c,r,p,u,sites):
            assert digest(u)==r['cmd']and int(r['task'])==t
            a=trace(lib,mean,p,u,sites,h)
            v=top(a)
            result=dict(case=c,task=t,initial=r['initial'],group=r['group'],motor=r['learned'],open_packets=len(a))
            for j,k in enumerate(arms):
                where=next((i for i,z in a if z[j]>lim[j]),None)
                assert bool(where)==bool(v[j]>lim[j])
                result.update({k:where,k+'_max':v[j],k+'_norm':v[j]/lim[j]})
                if where:
                    # Recompute without any pose beyond the alarm or command beyond its current packet.
                    early=trace(lib,mean,p[:where+1],u[:where+8],sites,h)
                    assert early[-1][0]==where and next(i for i,z in early if z[j]>lim[j])==where
                    np.testing.assert_array_equal(early[-1][1],dict(a)[where])
            table0.append(result)
            for step,z in a:series.append(dict(case=c,step=step,**dict(zip(arms,z))))
        for e in meta[str(t)]['val']:
            assert e not in ids
            k=f'e{e}_'
            observe(str(e),val[str(e)],clean[k+'p'],clean[k+'u'],clean[k+'sites'])
        for r in panel:
            if r['train_id']!=t:continue
            c=r['case_id'];b,s,u,q=tape(r)
            assert digest(s)==nr[c]['initial']and ref[c]['train']==t
            observe(c,nr[c],initial[c+'_wrist'],u,ref[c]['sites'])
    assert len(table0)==114==len({r['case']for r in table0})
    table('route_cases.csv',table0);table('route_steps.csv',series)
    files=take([F/k for k in ['route_lock.json','route_cases.csv','route_steps.csv','route_read.py']])
    put('route_read.json',dict(files=files,job=job()))
    print('PASS prefix invariance',len(table0),len(series))
if __name__=='__main__':run()