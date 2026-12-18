from mbase import *
from primitive import *
def main():
    check();verify('model.json');verify('pilot_lock.json')
    assert verify('pilot.json')['proceed']
    source()
    h=get('trial/locked.json');assert bt(raw('trial/choices.npz'))==h['sha']
    templates=get('trial/plan.json')['templates']
    v=ar('primitives.npz');c=nget('trial/choices.npz')
    states=get('trial/states.json');cases=[];xx=[];seen=set()
    assert len(states)==768
    for q in states:
        t=q['t'];j=q['seed']%1000
        assert q['block']==j//2 and 0<=j<128 and q['initial'][0]not in seen
        seen.add(q['initial'][0])
        for i,view in enumerate(V):
            xy=c[f't{t}_pred'][4*j+i]
            offset=geometry(xy,v[f't{t}_mean'])
            a,l,z,b=offset
            np.testing.assert_allclose(((b-l)*l).sum(1),0,atol=1e-14)
            np.testing.assert_allclose(np.linalg.norm(b,axis=1),np.linalg.norm(z,axis=1),rtol=0,atol=1e-14)
            xx.append(xy)
            cases.append(dict(q,scope='custom',id=f"{q['seed']}_{view}",offset=offset,view=view,**templates[str(t)]))
    assert len(cases)==len({q['id']for q in cases})==3072
    pack('site_input.npz',xy=np.stack(xx))
    files=local('make_lock.py','pilot.json','pilot_lock.json','model.json','run_phase.py','primitive.py','site_input.npz')
    put('lock.json',dict(files=files,cases=cases,job=job(),choices=h['sha'],planned=12288,extra_checks=24,order=arms))
    print('PASS locked',code('lock.json'),len(cases))
if __name__=='__main__':main()