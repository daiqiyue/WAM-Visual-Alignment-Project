"""Numerical tests only on archived training or development inputs and synthetic arrays."""
from estimand import *
from geometry import sources,displacement,digest,weights
def test():
    cpu()
    import study
    bank,meta=sources()
    assert len(bank)==186
    old=study.read(study.WR/'routes.json.gz')
    checked=0
    for i,r in enumerate(old):
        if i%128 not in [0,127]:continue
        for rec in r['routes']:
            x=displacement(rec['donor'],np.array(r['pose']),np.array(rec['xyz']))
            assert digest(x)==rec['field']
            checked+=1
    assert checked==384
    print('PASS registered fields 384')
    from study import IR
    import run_pairs as sim
    assert sim.freeze()==study.read(IR/'control_lock.json')
    a=np.zeros((6,128,2,4,3,1))
    a[:,::2,:,:,:,0]=1
    a[:,:,:,1:,1,0]=1
    a[:,:,:,0,2,0]=1
    b=extended(a)
    m,l,h=intervals(b.mean(2))
    np.testing.assert_array_equal(m[4,:,0],[.5,1,.5])
    np.testing.assert_array_equal(m[5,:,0],[0,.5,-.5])
    assert l[4,1,0]>.999999 and np.max(abs(resampling().sum(1)-1))<1.e-12
    v=(b[:,:,:,:,1]-b[:,:,:,:,0]).mean(2)
    m,l,h=intervals(v)
    assert abs(m[4,0]-.5)<1.e-14 and l[4,0]<.5<h[4,0]
    np.testing.assert_allclose(l[4],l[5],rtol=0,atol=1.e-13)
    print('PASS cluster sign, constant arm, paired increment and grouping tests')
if __name__=='__main__':test()
