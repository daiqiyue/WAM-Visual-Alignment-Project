from study import *
import numpy as np
import routes as common
from spatial import learn
import run_pairs as sim
from geometry import displacement,digest,sources
M=D/'transfer'
def contract():
    return hashes([M/k for k in ('plan.md','freeze.py','worker.py','driver.sbatch')]+[D/k for k in ('protocol.md','execution_lock.json','routes.py','control.py','ready.json','routes.json.gz','xy_features.zip','feature_map.json')]+[SV/n for n in ['coefficients.json','kernel.npz','spatial.py','fit.py','heads.json.gz']])
def freeze():
    cpu();assert contract()==read(M/'lock.json')
    op,m,sc=common.setup()
    training=op.inputs('train');targets=read(SV/'train_labels.json.gz')
    counts={}
    for t in T:
        excl=[r for r in training if r['t']!=t];ids={r['e']for r in excl}
        counts[t]=len(ids)
        coef=learn(excl,targets,op,True)
        np.testing.assert_allclose(m['cv'][str(t)][0],coef,atol=1.e-13,rtol=0)
    cases=read('routes.json.gz');sig=read('feature_map.json')['grids']
    new=[]
    with zipfile.ZipFile(archive('features'))as z:
        for c in cases:
            t=c['t'];s=c['seed'];v=np.array(c['pose'])
            name=f'features/{s}.npz';b=z.read(name)
            assert hashlib.sha256(b).hexdigest()==sig.pop(name)
            with np.load(io.BytesIO(b))as p:grids=p['grid']
            tmp=[]
            for i in range(8):
                eq,cont,kern=c['routes'][3*i:3*i+3]
                f=i//4;layer=op.h['models'][f'{t}:{f}']
                ori=common.estimate(grids[i%4],v,layer['camera'],layer['heads']['original'],'dino')
                x=np.array(eq['xyz'])
                feat=op.image(t,f,grids[i%4],v,x,ori)
                inp=dict(t=t,f=f,equal=x,orig=ori,feat=feat)
                ref,other=common.sanity.location(inp,op,m)
                np.testing.assert_array_equal(ref,np.array(cont['xyz']))
                swap,_=common.sanity.location(inp,op,{'residual':m['cv'][str(t)]})
                np.testing.assert_array_equal(swap[:,2],x[:,2])
                assert np.isfinite(swap).all()
                r=dict(eq,xyz=swap.tolist(),arm='excluded',field=digest(displacement(eq['donor'],v,swap)))
                tmp.append(r)
            new.append(dict(c,routes=tmp))
            if len(new)%128==0:print('verified task',t)
    assert len(new)==768 and not sig
    save(M/'proposals.json.gz',new)
    save(M/'ready.json',dict(lock=sha(M/'lock.json'),proposals=sha(M/'proposals.json.gz'),n_clean_sources=counts,n_decisions=6144,worst_mm=op.worst))
    print('PASS held-task coefficient reproduction and reference identity',counts)
if __name__=='__main__':
    if sys.argv[1]=='pin':save(M/'lock.json',contract())
    else:freeze()
