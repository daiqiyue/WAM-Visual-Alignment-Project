import numpy as np
from collections import Counter
import estimates as e
def compare(phase,flow):
    old={r['case']:r for r in phase if str(r['panel'])=='1'}
    assert len(old)==len(flow)==72
    match=[]
    for r in flow:
        p=old[r['case']]
        assert (int(r['task']),r['state'],r['view'])==(int(p['t']),p['initial'],p['view'])
        match.append(dict(case=r['case'],task=r['task'],state=r['state'],view=r['view'],**{'phase_'+a:int(p[a])for a in 'ALCB'},**{'sampler_'+a:int(r[a])for a in 'ALCB'}))
    return match
def effects(rows):
    key=sorted({(int(r['task']),r['state'])for r in rows})
    assert Counter(t for t,s in key)=={t:4 for t in e.TASKS}
    rng=np.random.default_rng(15122407)
    ids=(rng.integers(4,size=(20000,6,4))+np.arange(6)[None,:,None]*4).reshape(20000,24)
    idx={(int(v['task']),v['state'],v['view']):v for v in rows}
    out=[]
    for arm in 'LCA':
        def delta(t,s,v,name):
            r=idx[t,s,v];return int(r[name+'_B'])-int(r[name+'_'+arm])
        x=np.array([[[delta(t,s,v,m)for m in ['phase','sampler']]for v in e.CATS]for t,s in key])
        for view,values in [('clean',x[:,0]),('texture',x[:,1]),('light',x[:,2]),('edited',x[:,1:].mean(1)),('extra',x[:,1:].mean(1)-x[:,0])]:
            for name,d in [('phase',values[:,0]),('sampler',values[:,1]),('difference',values[:,0]-values[:,1])]:
                q=100*np.quantile(d[ids].mean(1),[.025,.975])
                out.append(dict(view=view,contrast='B-'+arm,policy=name,pp=100*d.mean(),lo=q[0],hi=q[1]))
    return out
if __name__=='__main__':
    import joint as j
    import article_v2 as a
    j.check();j.confirm('results.json');a.verify('plus_statistics.json')
    rows=compare(j.data(j.P0/'plus_paired.csv'),j.data('all_pairs.csv'))
    results=effects(rows)
    native={(r['view'],r['contrast']):r for r in j.data('effects.csv')if r['task']=='all'}
    h={(r['scope'],r['pair']):r for r in j.data(j.P0/'plus_contrasts.csv')if r['panel']=='1'}
    for r in results:
        if r['policy']=='difference':continue
        z=(native if r['policy']=='sampler'else h)[r['view'],r['contrast']]
        np.testing.assert_allclose(float(z['pp']),r['pp'],atol=1.e-9)
        if r['policy']=='sampler':
            for k in ('lo','hi'):np.testing.assert_allclose(float(z[k]),r[k],atol=1.e-9)
    j.table('paired_systems.csv',rows);j.table('systems.csv',results)
    j.put('systems.json',dict(job=j.job(),files=j.keys(['systems.py','systems_plan.md','results.json','paired_systems.csv','systems.csv',j.P0/'plus_paired.csv',j.P0/'plus_contrasts.csv'])))
    print('PASS same-case controller comparison')
