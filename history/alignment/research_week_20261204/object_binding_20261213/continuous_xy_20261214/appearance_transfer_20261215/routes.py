from study import *
import numpy as np
import decision as dec
from templates import families
sys.path.insert(0,str(SV))
import support as frozen
import sanity
from spatial import Optics
sys.path.pop(0)
from research_week_20261204.scene_visual.vision import estimate
def lock():
    return hashes([D/n for n in ('checks.py','reproduce.py','geometry.py','estimand.py')]+[SV/n for n in 'protocol.md spatial.py value.py support.py former.py sanity.py heads.json.gz bank.json.gz coefficients.json kernel.npz trained.json replay.json'.split()]+[D/n for n in 'study.py routes.py processor.sbatch encoder_lock.json pixel_lock.json protocol.md cases.json'.split()]+[IR/n for n in 'control_lock.json rates.json decision.py counts.py split.json'.split()]+[Q/'lab.py',J/'scene_visual/vision.py',J/'scene_registered_demo/run.py',WR/'ready.json',WR/'feature_map.json'])
def setup():
    cpu()
    assert lock()==read('route_lock2.json')
    frozen.check('lock.json');frozen.check('trained.json');frozen.check('train_inputs.json')
    p={k:v for v,k in (line.split('  ',1)for line in (SV/'SHA256SUMS').read_text().splitlines())}
    assert all(p[f.name]==sha(f) for f in (Path(k) for k in lock())if f.parent==SV)
    assert sha(SV/'site_value.zip')=='bc7a5c82b22336ec7198202f36596a478918c5f7aaa13e9722464d355c26c6b6'
    assert dec.recover()==read(IR/'rates.json')
    m=Optics().restore()
    scores=read(IR/'rates.json')['scores']
    for t in T:
        lib={a['e']:a for a in dec.lab.bank(t)}
        assert m.h['folds'][str(t)]==read(IR/'split.json')['split'][str(t)]
        for e,b in lib.items():
            for k in ('pose','points','cmd'):np.testing.assert_array_equal(m.bank[e][k],b[k])
        for fold in range(2):
            look=m.h['models'][f'{t}:{fold}'];f=m.h['folds'][str(t)][fold]
            assert set(f['location']).isdisjoint(f['motion'])
            assert set(f['motion'])==set(look['library'])==set(map(int,scores[str(t)][fold]))
            assert set(f['motion']+f['location'])==set(lib)
    return m,frozen.read('coefficients.json'),scores
def propose(bundle,t,f,view,v,grid):
    op,coeff,scores=bundle
    layer=op.h['models'][f'{t}:{f}']
    lib={j:{'e':j,**op.bank[j]}for j in layer['library']}
    orig,eq=[estimate(grid,v,layer['camera'],layer['heads'][arm],'dino')for arm in ('original','equal')]
    menu,j=dec.select(lib,v,orig,scores[str(t)][f])
    feat=op.image(t,f,grid,v,eq,orig)
    cont,others=sanity.location(dict(t=t,f=f,feat=feat,equal=eq,orig=orig),op,coeff)
    ker=eq.copy()
    for g in op.group(t):ker[g,:2]=others['kernel'][g]*.001
    rows=[]
    for arm,xyz in zip(('equal','continuous','kernel'),[eq,cont,ker]):
        assert np.isfinite(xyz).all()
        np.testing.assert_array_equal(xyz[:,2],eq[:,2])
        for k,h in enumerate(layer['heads']['original']):
            if h['fixed']:np.testing.assert_array_equal(eq[k],xyz[k])
        field=dec.lab.digest(dec.lab.shift(dec.actions,lib[j],v,xyz))
        rows.append(dict(appearance=view,fold=f,arm=arm,donor=j,menu=menu,field=field,xyz=xyz.tolist()))
    return rows
def preflight():
    bundle=setup()
    prev=read(WR/'routes.json.gz');g=read(SV/'dev_continuous.json.gz')
    oldkeys={r['e']for r in g};newkeys={r['seed']for r in read('cases.json')['cases']}
    assert len(oldkeys)==len(newkeys)==768 and not oldkeys&newkeys
    sig=read(WR/'feature_map.json')['grids'];mx=0.;n=0
    with zipfile.ZipFile(Z.with_name('weight_features.zip'))as h:
        for i,r in enumerate(prev):
            if r['seed']%1000!=0:continue
            key='features/%s.npz'%r['seed'];b=h.read(key)
            assert hashlib.sha256(b).hexdigest()==sig[key]
            with np.load(io.BytesIO(b))as d:p=d['grid']
            for a in range(8):
                new=propose(bundle,r['t'],a//4,families[a%4],np.array(r['pose']),p[a%4])
                old=r['routes'][4*a+2]
                for k in ('arm','donor','appearance','menu','field','xyz'):assert new[0][k]==old[k],k
                y=g[8*i+a];assert y['e']==r['seed']and y['f']==a//4 and y['view']==families[a%4]
                mx=max(mx,float(abs(np.array(new[1]['xyz'])[:,:2]-y['xy_m']).max()))
                n+=1
    assert n==48 and mx<1e-10
    save('reproduced.json',dict(n=n,max_abs_m=mx,lock=sha(D/'route_lock2.json'),job=os.environ['SLURM_JOB_ID']))
    print('PASS frozen positions, all anchor digests and original selection',n,mx)
def prepare():
    bundle=setup()
    assert read('reproduced.json')['lock']==sha(D/'route_lock2.json')
    seen,images=dec.past()
    for old in [IR,WR,D.parent]:
        route=read(old/'routes.json.gz')
        for x in (route['cases'] if old==IR else route):
            seen.add(x['initial'][0]);seen.add(dec.lab.digest(np.asarray(x['reset'])))
        for z in read(old/('scoring.json.gz'if old==IR else 'labels.json.gz')):images.update(z['images'])
    known=[len(seen),len(images)]
    fc=read('frame_check.json')
    assert fc['files']==read('feature_map.json')['files'] and fc['states']==768 and fc['images']==3072
    maps=read('feature_map.json')
    assert maps['lock']==sha(D/'encoder_lock.json')and maps['images']==len(maps['grids'])*4==24*N
    verify(maps['files']);keys=maps['grids'].copy()
    contract=sha(D/'pixel_lock.json');cases=[];scores=[];expected=read('cases.json')['cases']
    with zipfile.ZipFile(archive('features'))as z:
        assert len(keys)==len(z.namelist())==6*N
        for t in T:
            with zipfile.ZipFile(frames(t))as h:
                assert len(set(h.namelist()))==len(h.namelist())==N
                for j in range(N):
                    s=1215040000+1000*t+j
                    assert expected[len(cases)]==dict(t=t,seed=s)
                    name=f'{s}.npz';key='features/'+name
                    raw=h.read(name);feat=z.read(key)
                    assert hashlib.sha256(feat).hexdigest()==keys.pop(key) and hashlib.sha256(raw).hexdigest()==fc['cases'][name]
                    with np.load(io.BytesIO(raw))as u,np.load(io.BytesIO(feat))as a:
                        assert str(u['contract'])==contract and int(u['seed'])==s and int(u['t'])==t
                        assert str(a['contract'])==maps['lock'] and u['image'].tolist()==a['image'].tolist()
                        sig=u['initial'].tolist();reset=u['reset'];v=u['pose'];imgs=u['image'].tolist()
                        assert len(sig)==6 and sig[0]not in seen and dec.lab.digest(reset)not in seen and images.isdisjoint(imgs)
                        images.update(imgs);seen.update([sig[0],dec.lab.digest(reset)])
                        routes=[]
                        for f in range(2):
                            for view,g in zip(families,a['grid']):
                                routes.extend(propose(bundle,t,f,view,v,g))
                        assert len(routes)==24
                        cases.append(dict(t=t,seed=s,pose=v.tolist(),initial=sig,reset=reset.tolist(),routes=routes))
                        scores.append(dict(t=t,seed=s,initial=sig[0],truth=u['truth'].tolist(),images=imgs,input_hash=hashlib.sha256(raw).hexdigest()))
            print('sealed task',t)
    assert not keys and len(cases)==6*N and len(images)==known[1]+24*N
    save('routes.json.gz',cases);save('labels.json.gz',scores)
    save('ready.json',dict(job=os.environ['SLURM_JOB_ID'],old=known,worst_mm=bundle[0].worst,files=hashes([D/n for n in ['routes.json.gz','labels.json.gz','feature_map.json','route_lock2.json','reproduced.json']])))
    print('PASS',len(cases),len(cases)*24,known,sha(D/'ready.json'))
if __name__=='__main__':
    if sys.argv[1]=='pin': save('route_lock2.json',lock())
    elif sys.argv[1]=='preflight': preflight()
    elif sys.argv[1]=='prepare': prepare()
    else:raise ValueError('invalid mode')
