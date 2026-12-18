from verify_pair import *
from statistics_new import test
def check():
    cpu()
    import study,run_pairs as sim
    assert sim.freeze()==study.read(study.IR/'control_lock.json')
    test()
    from control import apply,jobs
    old=study.read(study.D.parent/'routes.json.gz')
    bank,meta=sources()
    assert len(bank)==186
    for r in old[::16]:
        for x in r['routes'][1:3]:
            assert digest(displacement(x['donor'],np.array(r['pose']),np.asarray(x['xyz'])))==x['field']
    fake=[dict(t=t,seed=1215040000+t*1000+i,pose=None,initial=None,reset=None,routes=list(range(24)))for t in T for i in range(128)]
    import control
    control.read=lambda name:fake
    pilot,work=jobs()
    assert [len(work[i])for i in range(32)]==[186]+[192]*31 and len(pilot)==6
    pairs=set()
    for x,j,p in pilot+sum(work.values(),[]):
        key=(x['seed'],j)
        assert key not in pairs and x['routes']==[3*j+1,3*j+2]
        pairs.add(key)
    assert len(pairs)==6144
    print('PASS subset, frozen fields, independent preflight and complete 6144 matched assignments')
if __name__=='__main__':check()
