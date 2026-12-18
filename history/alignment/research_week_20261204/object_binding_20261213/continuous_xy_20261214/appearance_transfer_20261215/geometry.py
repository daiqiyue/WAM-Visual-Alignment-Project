"""Independent transfer geometry using locked decisions, without any completion labels."""
from estimand import *
from scipy.spatial.transform import Rotation
from fractions import Fraction
@lru_cache
def sources():
    # Flat private transfer library, stages only the training partition.
    if not (D/'library.npz').exists():
        import study
        support=study.read(study.SV/'heads.json.gz')
        rates=study.read(study.IR/'rates.json')['scores']
        meta=study.read(study.NR/'inputs.json')['tasks']
        d={};sets={}
        for t in T:
            p=study.B/f'task_{t}';u=study.read(p/'verified.json')
            assert study.sha(p/'library.npz')==u['bank']
            sets[t]=dict(train=u['train_ids'],names=meta[str(t)]['names'],folds=support['folds'][str(t)],
                         targets=support['targets'][str(t)],sites=support['sites'][str(t)],history=rates[str(t)])
            with np.load(p/'library.npz',allow_pickle=False)as z:
                for i in u['train_ids']:
                    for tag in ('pose','points','cmd'):
                        k=f'e{i}_{tag}';assert k not in d
                        d[k]=z[k]
        assert len(d)==558
        put('library.json',sets)
        z=io.BytesIO()
        np.savez_compressed(z,**d)
        store('library.npz',z.getvalue())
    with np.load(D/'library.npz',allow_pickle=False)as z:
        allarrays={n:z[n]for n in z.files}
    bank={}
    for k,v in read('library.json').items():
        for i in v['train']:
            bank[i]={tag:allarrays[f'e{i}_{tag}']for tag in ('pose','points','cmd')}
    return bank,read('library.json')
def digest(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
@lru_cache
def weights(movie):
    # Match the correction at the actual packet times, including start wrist weight.
    z=sources()[0][movie];ref=z['pose'];src=np.vstack((ref[0,:3],z['points']))
    dist=np.square(ref[:,None,:2]-src[None,:,:2]).sum(-1)
    w=(.01**2+dist)**-1.5;w=w/w.sum(axis=1,keepdims=True)
    return w,src,min(520,len(z['cmd']))
def displacement(i,start,p):
    w,src,_=weights(i)
    return w@(np.vstack([start[:3],p])-src)
def plans():
    cases=read('routes.json.gz');labs=read('labels.json.gz')
    ready=read('ready.json')
    for k,v in ready['files'].items():assert hashfile(Path(k).name)==v
    assert len(cases)==len(labs)==768
    assert len(set(l['initial']for l in labs))==768
    assert len(set(im for l in labs for im in l['images']))==3072
    return cases,labs
def verify():
    cpu()
    cases,labs=plans();bank,h=sources();out=[];maxdiff=0
    for s,y in zip(cases,labs):
        t=s['t'];seed=s['seed'];meta=h[str(t)]
        assert y['seed']==seed and t==y['t'] and y['initial']==s['initial'][0]
        truth=np.array(y['truth']);v=np.array(s['pose']);n=len(truth)
        assert len(meta['names'])==n
        ix,jx=np.array(meta['targets'],int).T
        sites=meta['sites'];sel=set(sum(sites,[]));fix=sorted(set(range(n))-sel)
        assert len(sites)==3+(t==0)
        if t==6:assert len(sites[-1])==2
        for f in (0,1):
            base=s['routes'][12*f:12*f+3];b0=base[0]['donor']
            w0,_,cap0=weights(b0);w0=w0[:cap0:8,1:]
            for a,view in enumerate(V[:4]):
                group=s['routes'][12*f+3*a:12*f+3*a+3]
                i=group[0]['donor'];menu=group[0]['menu']
                lib=meta['folds'][f]['motion']
                assert set(lib).isdisjoint(meta['folds'][f]['location']) and len(menu)==6 and set(menu)<=set(lib)
                hits=meta['history'][f]
                assert i==max(menu,key=lambda k:Fraction(hits[str(k)][0]+1,hits[str(k)][1]+2))
                mat,_,cap=weights(i);w=mat[:cap:8,1:];ref=np.array(group[0]['xyz'])
                for j,(method,x)in enumerate(zip(A,group)):
                    assert x['arm']==method and x['appearance']==view and x['fold']==f and x['donor']==i and x['menu']==menu
                    p=np.array(x['xyz']);p0=np.array(base[j]['xyz'])
                    assert np.isfinite(p).all()and np.array_equal(p[:,2],ref[:,2]) and np.array_equal(p[fix],ref[fix])
                    field=displacement(i,v,p);assert digest(field)==x['field']
                    u=1000*(p-truth)[:,:2];q=1000*(p-p0)[:,:2]
                    sq=np.square(u).sum(-1)
                    xy=float(np.mean([np.mean(sq[g])for g in sites]))
                    mag=np.linalg.norm(u,axis=1)
                    rms=lambda z:np.sqrt(np.sum(z*z,axis=1).mean())
                    ideal=displacement(i,v,truth)
                    err=w@u;actual=(field-ideal)[:cap:8,:2]*1000
                    maxdiff=max(maxdiff,float(np.max(abs(err-actual))))
                    out.append(dict(task=t,seed=seed,fold=f,view=view,arm=method,donor=i,clean_donor=b0,changed_motion=int(i!=b0),
                           xy_mm2=xy,site_mm=np.mean([np.mean(mag[g])for g in sites]),object_mm=mag[ix].mean(),destination_mm=mag[jx].mean(),
                           relative_mm=np.linalg.norm(u[ix]-u[jx],axis=1).mean(),path_mm2=rms(err)**2,path_mm=rms(err),drift_mm=rms(w0@q),
                           peak_mm=np.linalg.norm(err,axis=-1).max(),gap_equal_mm=rms(w@((p-ref)[:,:2]*1000))))
    assert maxdiff<1.e-8 and len(out)==18432
    metrics=list(out[0])[8:]
    table('localization.csv.gz',out)
    by_arm(ordered(out,metrics),metrics,'geometry')
    put('location_check.json',dict(max_abs_mm=maxdiff,observations=6144,sites_checked=len(out),receipts={k:hashfile(k)for k in ['ready.json','library.npz','library.json','geometry.py','estimand.py','localization.csv.gz']}))
    print('PASS geometry on all 18432 plans. Max discrepancy in mm',maxdiff)
if __name__=='__main__':verify()
