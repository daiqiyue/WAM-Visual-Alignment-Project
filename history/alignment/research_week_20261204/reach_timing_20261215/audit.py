from tools0 import *
from scipy.spatial.distance import cdist
def do():
    check();guard()
    for n in ['valid.json','native.json','support.json','motion_receipt.json','route_result.json','route_lock.json','second_receipt.json','sites.json','frozen.json']:verify(n)
    d=ar0('clean.npz');t=old.npget('actions.npz');lib=old.npget('weights.npz')
    mount=ar0('cohort.npz')
    arms=['Raw','Mean','A','B','Mirror']
    topo=get0('route_lock.json')['tasks']
    groups=[csv0('route_cases.csv'),csv0('second_cases.csv')]
    assert not ({r['initial']for r in groups[0]} & {r['initial']for r in groups[1]})
    pri=npget('verified_starts.npz');base=read('named_sites.json')['cases']
    second=get0('sites.json')['cases']
    held=csv0('route_crossfit.csv')
    details={r['case_id']:r for r in read('panel.json')['cases']}
    bdata={v['case']:v for v in csv0('native_episodes.csv')}
    raw={r['case_id']:tape(r)[2]for r in details.values()}
    meta=get0('frozen.json')
    errors=[];checks=0;max_motor=0
    for i,rs in enumerate(groups):
        steps=defaultdict(list)
        for w in csv0(['route_steps.csv','second_steps.csv'][i]):steps[w['case']].append(w)
        for r in rs:
            c=r['case'];q=r['task'];cfg=topo[q];ids=cfg['ids']
            mean=lib['t'+q+'_actual'][:,::2].mean(axis=0)
            if c.isdecimal():
                p=d['e'+c+'_p'][::8,:3];y=d['e'+c+'_sites'];u=d['e'+c+'_u']
                assert int(c)not in meta['train']
            elif i==0:
                p=pri[c+'_wrist'][::8];y=np.array(base[c]['sites']);u=raw[c]
            else:
                p=mount[c+'_p'][:,:3];y=np.array(second[c]['sites']);u=mount[c+'_u']
            closes=np.flatnonzero(u[:,6]>0)
            stop=closes[0]if len(closes)else len(u)
            n=min(cfg['horizon']//8,max(0,stop//8-1))
            assert len(steps[c])==int(r['open_packets'])==n
            # Scalar implementation of the detector, independent of online extraction code.
            def describe(v):
                m=np.mean(v,axis=0);return list(m)+list(np.mean(abs(v),axis=0))+[np.linalg.norm(m[s])for s in [slice(2),slice(3),slice(3,None)]]+[np.mean([np.linalg.norm(z[:3])for z in v])]
            det=meta['detector'];hit=''
            for j in range(stop//8):
                k=j*8;x=u[k:k+8,:6]
                z0=np.zeros((8,6)) if not k else u[k-8:k,:6]
                a,b,f,g=[np.array(describe(l))for l in [z0,x[:4],x[4:],x[6:]]]
                inp=np.hstack((a,b,f,g,f-a,f-b,g-b))
                inp=np.maximum(-4.,np.minimum(4.,(inp-det['m'])/det['s']))
                val=np.sum(np.hstack((1.,inp,inp**2))*det['w'])
                threshold=np.log(meta['learned']/(1-meta['learned']))
                if val>=threshold:hit=str(k);break
            assert r['motor']==hit,(r,hit)
            max_motor+=1
            for l,a in enumerate(arms):
                values=[]
                for e in ids:
                    seq=t[f'e{e}_cmd'];cl=int(np.where(seq[:,6]>0)[0][0])
                    xyz=t[f'e{e}_pose'][:cl+1,:3].astype(float)
                    pick=t[f'e{e}_pose'][t[f'e{e}_ix'][::2],:2]
                    slot=np.argmin(((pick-xyz[-1,:2])**2).sum(1))
                    path=xyz-xyz[0]+p[0]
                    delta=np.vstack((path[-1,:2],mean[slot],y[0,2*slot],y[1,2*slot],2*mean[slot]-y[1,2*slot]))[l]-path[-1,:2]
                    lengths=np.r_[0.,np.sqrt((np.diff(xyz,axis=0)**2).sum(1))].cumsum()
                    path[:,:2]+=np.outer(lengths/lengths[-1],delta)
                    values.append(cdist(p[1:n+1],path).min(axis=1))
                distances=1000*np.sort(values,axis=0)[2]
                stored=np.array([float(b[a])for b in steps[c]])
                np.testing.assert_allclose(distances,stored,atol=1.e-8,rtol=0)
                errors.extend(np.abs(distances-stored).tolist());checks+=len(distances)
                reference=np.array(sorted(float(b[a])for b in held if b['t']==q))[int(np.ceil((len(ids)-1)*.9))]
                assert abs(cfg['limits'][l]-reference)<1.e-9
                which=np.flatnonzero(distances>reference)
                assert r[a]==(str(8*(int(which[0])+1))if len(which)else'')
    assert max_motor==198
    loc={r['case']:r for j in range(6)for r in read(f'side{j}.json')['rows']}
    pts={};eps={r['case']:r for r in get0('motion.json')['cases']}
    for j in range(8):
        z=ar0(f'phys{j}.npz')
        for k,v in z.items():
            if k!='meta':assert k not in pts;pts[k]=v
    verify_records=[]
    for c,r in eps.items():
        ref=(np.array(loc[c]['truth'])+np.array(loc[c]['offset']))[r['slot']]
        k=r['k'];pref=pri[c+'_wrist'];u=raw[c]
        assert k==int(bdata[c]['learned'])and np.all(u[:k+8,6]<0)
        assert r['stop']==int(np.where(u[:,6]>0)[0][0])
        np.testing.assert_array_equal(pts[c+'_N'],pref[:r['stop']+1])
        for arm in r['arms']:
            start=k+int(arm.endswith('_later'))*8
            np.testing.assert_array_equal(pts[c+'_'+arm][:start+1],pref[:start+1])
            v=u[:r['stop']].copy();inc=np.array(r['inc'])['AB'.index(arm[0])]
            np.testing.assert_allclose(np.linalg.norm(inc),.0375,rtol=0,atol=1.e-12)
            v[start:start+8,:2]+=inc
            assert digest(v)==r['arms'][arm]['cmd']and r['arms'][arm]['clip']==0
        verify_records.append(dict(case=c,ref_x=ref[0],ref_y=ref[1],trigger=k,end=r['stop'],native_prefix=digest(pts[c+'_N'])))
    table('scoring_only.csv',verify_records)
    files=take([F/k for k in ['route_result.json','second_receipt.json','scoring_only.csv','audit.py','motion_receipt.json','support.json']])
    put('audit.json',dict(job=job(),motor_histories=max_motor,distances=checks,max_discrepancy_mm=max(errors),simulations=len(pts),files=files))
    print('PASS independent',checks,max(errors),max_motor,len(pts))
if __name__=='__main__':do()