from route import *
def main():
    check();guard();verify('audit.json')
    lib=old.npget('actions.npz');w=old.npget('weights.npz')
    rule=get0('route_lock.json')['tasks']
    data=[];scores=[]
    paths=[npget('verified_starts.npz'),ar0('cohort.npz')]
    sites=[read('named_sites.json')['cases'],get0('sites.json')['cases']]
    for i,src in enumerate(['route','second']):
        rows=[r for r in csv0(src+'_cases.csv')if r['group']!='Clean demos']
        base={r['initial']:r for r in rows if r['group']=='Clean'}
        assert len(base)==[24,12][i]
        def coords(r):
            k=r['case'];n=int(r['open_packets'])+1
            p=paths[i][k+'_p'][:n,:3]if i else paths[i][k+'_wrist'][::8][:n]
            assert len(p)==n
            return p,np.array(sites[i][k]['sites'])
        for r in rows:
            if r['group']=='Clean':continue
            clean=base[r['initial']];assert clean['task']==r['task']
            k=r['task'];t=int(k);cfg=rule[k]
            demos,horizon=reference(cfg['ids'],lib,t)
            mean=model(t,w)['mean']
            p,y=zip(*[coords(x)for x in (clean,r)])
            np.testing.assert_allclose(p[0][0],p[1][0],atol=1e-8,rtol=0)
            n=min(map(len,p))-1
            series={}
            for a in range(2):
                for b in range(2):
                    q=templates(demos,mean,p[a][0],y[b])
                    d=[at(q,p[a][0],pt)/cfg['limits']for pt in p[a][1:]]
                    series[a,b]=np.array([np.zeros(5),*d])
                    if a==b:
                        orig=[clean,r][a]
                        np.testing.assert_allclose(series[a,b].max(0),[float(orig[m+'_norm'])for m in arms],atol=1e-10,rtol=0)
            for L in ['natural','shared']:
                for j,m in [(2,'A'),(3,'B')]:
                    cc,ce,ec,ee=[v[:n+1 if L=='shared' else None,j].max()for v in series.values()]
                    path=.5*((ec-cc)+(ee-ce));site=.5*((ce-cc)+(ee-ec))
                    assert abs(ee-cc-path-site)<1.e-10
                    data.append(dict(panel=i+1,scope=L,arm=m,case=r['case'],clean=clean['case'],task=k,initial=r['initial'],group=r['group'],common=n,cc=cc,ce=ce,ec=ec,ee=ee,path=path,site=site))
    assert len(data)==480
    for i,label in [(1,'Edits'),(2,'Edits'),(2,'Sensor Noise')]:
        for scope in ['natural','shared']:
            for arm in 'AB':
                g=[r for r in data if r['panel']==i and (r['group'] in CATS[1:] if label=='Edits'else r['group']==label)and r['arm']==arm and r['scope']==scope]
                assert len(g)==(48 if label=='Edits'else 24)
                q={k:np.array([r[k]for r in g])for k in ['cc','ce','ec','ee','site','path']}
                v={k:int(sum(q[k]>1))for k in ['cc','ce','ec','ee']}
                flips=lambda k:int(sum((q['ee']>1)!=(q[k]>1)))
                scores.append(dict(panel=i,group=label,scope=scope,arm=arm,n=len(g),**v,swap_site=flips('ec'),swap_path=flips('ce'),change=np.mean(q['ee']-q['cc']),path=q['path'].mean(),site=q['site'].mean(),abs_path=np.mean(abs(q['path'])),abs_site=np.mean(abs(q['site'])),no_common=sum(r['common']==0 for r in g)))
    table('exchange.csv',data);table('exchange_means.csv',scores)
    put('exchange.json',dict(job=job(),files=take([F/n for n in ['exchange_protocol.md','exchange.py','audit.json','exchange.csv','exchange_means.csv']])))
    print('PASS four-cell',len(data))
if __name__=='__main__':main()