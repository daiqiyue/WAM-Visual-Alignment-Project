"""Portable check of the additional diagnostics. Only Python and NumPy are needed."""
from verify_numbers import *
import basis,systems
def extra():
    with np.load(F/'probe_tensors.npz',allow_pickle=False)as z:
        checkrows(basis.sequence(z,value('probe_inputs.json')['frames']),'sequence.csv')
    checkrows(basis.physical(F,rows('local.csv')),'within_block.csv')
    checkrows(systems.effects(rows('paired_systems.csv')),'systems.csv')
    phase=rows('paired_systems.csv')
    flow={r['case']:r for r in rows('all_pairs.csv')}
    for r in phase:
        q=flow[r['case']]
        for k in ['task','state','view']:assert r[k]==q[k]
        for k in 'ALCB':assert q[k]==r['sampler_'+k]
    a=rows('v184_updates.csv');assert [int(v['step'])for v in a]==list(range(10001,15001))
    assert len({x['window']for x in a})==4880 and len({x['window'].split(':')[0]for x in a})==308
    for field in ['action','video']:
        for side in ['base','candidate']:
            k=side+'_'+field
            for p in rows('v184_trends.csv'):
                v=[float(x[k])for x in a[int(p['first'])-10001:int(p['last'])-10000]if x[k]!='']
                assert np.isclose(np.mean(v),float(p[k]))
    v=rows('v184_pairs.csv')
    assert len(v)==len({x['case']for x in v})==140
    for p in rows('v184_counts.csv'):
        view=p['view']
        trials=[x for x in v if (x['category']!='Clean'if view=='OOD'else x['category']==view)]
        assert int(p['n'])==len(trials)
        for k in ['base','aligned']:assert sum(int(x[k])for x in trials)==int(p[k])
        assert [int(p[k])for k in ['wins','losses']]==[sum(int(x['aligned'])-int(x['base'])==j for x in trials)for j in [1,-1]]
    print('Matched sensitivity to timing, cross-controller figures and historical paired study')
if __name__=='__main__':
    assert (F/'SHA256SUMS').is_file()
    out=audit();extra()
    print('PASS',out)
