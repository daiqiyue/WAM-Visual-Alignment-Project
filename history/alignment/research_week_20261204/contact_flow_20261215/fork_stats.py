"""Summaries of local interventions, keeping endpoints aligned."""
import numpy as np
def describe(rows):
    ans=[]
    for scope,arms in [('common','ALCB'),('approach','B')]:
        for arm in arms:
            for view in ['all','edited','clean']:
                q=[x for x in rows if x['scope']==scope and x['arm']==arm and (view=='all'or (x['view']=='Clean')==(view=='clean'))]
                assert q
                def arr(label):return np.array([float(x[label])for x in q])
                norm=arr('sqnorm').sum()
                r=dict(scope=scope,arm=arm,view=view,n=len(q),short=int((arr('n')<8).sum()),clip=int(arr('clipped').sum()),request=arr('requested_mm').mean(),extra_axes=arr('leak_mm').mean())
                for v in ['guided','direct','xy']:
                    r[v+'_distance']=arr(v+'_mm').mean()
                    r[v+'_median']=np.median(arr(v+'_mm'))
                    r[v+'_gain']=arr(v+'_gain').mean()
                    r[v+'_projection']=arr(v+'_dot').sum()/norm
                    r[v+'_opposite']=int((arr(v+'_dot')<0).sum())
                ans.append(r)
    return ans
def main():
    import joint as j
    from core import linesof
    j.check()
    plan=j.confirm('frozen.json')
    w=np.asarray(j.load0('calibration.json')['w'])
    records=[];sources=['fork_stats.py','fork_protocol.md'];missing=[]
    for tag in ['pilot',*map(str,range(12))]:
        q=j.confirm(f'fork_{tag}.json')
        sources.append(f'fork_{tag}.json');missing+=q['missing']
        mem=j.db(f'fork_{tag}.npz')
        subset=j.data(f'fork_{tag}.csv')
        lookup={(r['case'],r['arm']):r for r,x in linesof(j.F/f'actions_{tag}.bin')}
        assert len(mem)==q['n']==len(subset)
        for r in subset:
            c,a,s=r['case'],r['arm'],r['scope']
            v=lookup[c,a];k=int(r['k']);d=v['packets'][k//8]
            paths=mem[c+'_'+a+'_'+s]
            assert paths.shape==(4,9,3)
            n=int(r['n']);e=paths[:,n,:2];assert np.isfinite(e).all()
            point=d['info']['point']
            np.testing.assert_array_equal(paths[0],v['wrist'][k:k+9])
            np.testing.assert_array_equal(paths[:,0],np.tile(paths[0,0],(4,1)))
            h=np.zeros(8)
            for t in range(n):h[:t+1]+=w[:t+1][::-1]
            target=h@np.array(d['requested'])*1000.
            def close(a,b):np.testing.assert_allclose(a,b,rtol=0,atol=1.e-9)
            close(target@target,float(r['sqnorm']))
            for i,z in enumerate(['guided','raw','direct','xy']):
                if i==1:continue
                delta=1000*(e[i]-e[1])
                close(delta@target,float(r[z+'_dot']))
                close(np.linalg.norm(delta),float(r[z+'_mm']))
                close(1000*(np.linalg.norm(e[1]-point)-np.linalg.norm(e[i]-point)),float(r[z+'_gain']))
        records+=subset
    assert len(set((x['case'],x['arm'],x['scope'])for x in records))==len(records)
    for name,n in [('common',4),('approach',1)]:
        m=[r for r in records if r['scope']==name]
        assert len(m)==n*(72-sum(s==name for c,s in missing))
    j.table('local.csv',records)
    j.table('local_summary.csv',describe(records))
    j.put('local_check.json',dict(job=j.job(),records=len(records),missing=missing,files=j.keys(sources+['local.csv','local_summary.csv'])))
    print('PASS local',len(records),missing)
if __name__=='__main__':main()