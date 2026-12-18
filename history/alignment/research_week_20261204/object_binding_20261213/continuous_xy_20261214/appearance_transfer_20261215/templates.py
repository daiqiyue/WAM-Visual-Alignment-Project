from study import *
import math,random,xml.etree.ElementTree as ET
families=['clean','light','texture','sensor']
def make(k):
    r=random.Random(1215263600+k)
    u=r.uniform
    def lamp():
        theta=u(0,2*math.pi);amp=u(.18,.95);power=u(.25,1.05);tint=u(-.38,.38)
        return dict(direction=[amp*math.cos(theta),amp*math.sin(theta),-1.],
                    diffuse=[power*(1+tint),power*u(.82,1.12),power*(1-tint)],specular=u(.05,.65))
    lamps=[lamp(),lamp()]
    waves=[]
    for low,high in [(1,3),(2,6),(4,12),(10,20),(20,40),(36,60)]:
        kx=r.randint(low,high)
        waves.append([kx,r.randint(-kx,kx),u(0,math.tau)])
    a=[r.randint(30,108)for _ in range(3)]
    b=[r.randint(160,237)for _ in range(3)]
    return dict(block=k,lamps=lamps,material=dict(waves=waves,a=a,b=b),camera=dict(peak=u(28,148),read_sd=u(2,10),line_sd=u(.5,5)))
def roster():
    last=load(D.parent/'cases.json')
    prev=[load(path/'cases.json')for path in [IR,WR,D.parent]]
    files=[D/n for n in ('protocol.md','study.py','templates.py','draw.py','render.sbatch')]+[q/'cases.json'for q in [IR,WR,D.parent]]
    files.extend([SV/'heads.json.gz',SV/'kernel.npz',SV/'coefficients.json',D.parent/'route_lock2.json'])
    old=load(D.parent/'route_lock2.json')
    for f in files[-4:-1]:assert sha(f)==old[str(f)]
    configs=[make(k)for k in range(32)]
    for f in ['lamps','material','camera']:assert len(set(json.dumps(c[f])for c in configs))==32
    groups={};seeds=[]
    for i in T:
        t=str(i);x=last['templates'][t]
        assert all(p['templates'][t]['bddl_hash']==x['bddl_hash'] for p in prev)
        assert sha(x['bddl'])==x['bddl_hash']
        files.append(Path(x['bddl']))
        groups[t]=dict(bddl=x['bddl'],bddl_hash=x['bddl_hash'],name=x['name'],table='tex-table' if i==6 else 'tex-living_room_table')
        seeds.extend(dict(t=i,seed=1215040000+1000*i+j)for j in range(N))
    hist=load(Q/'previous.json')+load(Q/'cases.json')['trials']+load(A/'second_grasp/cases.json')['rows']+load(NR/'fresh_lock.json')['cases']
    seen={x['seed']for x in hist+sum([p['cases']for p in prev],[])}
    assert len({x['seed']for x in seeds}-seen)==6*N
    return dict(templates=groups,configs=configs,files=hashes(sorted(set(files))),cases=seeds,previous_seeds=len(seen),
        old_exposure=[{k:{a:v[a]['template']for a in families[1:]}for k,v in p['templates'].items()}for p in prev])
if __name__=='__main__':
    r=roster()
    save('cases.json',r)
    print(len(r['configs']),len(r['cases']),r['previous_seeds'],sha(D/'cases.json'))
