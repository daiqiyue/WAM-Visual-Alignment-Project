from tools0 import *
from predict import fit,feature,output,model
arms=['Raw','Mean','A','B','Mirror']
def reference(ids,tr,t):
    lib=[]
    for e in ids:
        z=f'e{e}_';u=tr[z+'cmd'];i=int(np.flatnonzero(u[:,6]>0)[0])
        x=tr[z+'pose'][:i+1,:3].astype(float)
        roles=tr[z+'pose'][tr[z+'ix'][::2],:2]
        s=int(np.argmin(np.linalg.norm(roles-x[-1,:2],axis=1)))
        walk=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(x,axis=0),axis=1))]
        assert walk[-1]>0 and i>=8
        lib.append((e,s,x-x[0],(walk/walk[-1])[:,None]))
    assert len(lib)>3
    return lib,int(np.median([len(x[2])-1 for x in lib])//8)*8
def templates(lib,mean,p0,pred):
    slots=[m[1]for m in lib]
    centers=mean[::2]
    A,B=np.asarray(pred)[:,::2]
    q=np.stack([centers,centers,A,B,2*centers-B])
    paths=[]
    for e,s,x,alpha in lib:
        goal=q[:,s]-p0[:2]
        h=np.broadcast_to(x,(len(arms),*x.shape)).copy()
        h[1:,:,:2]+=alpha*(goal[1:]-x[-1,:2])[:,None,:]
        np.testing.assert_allclose(h[1:,-1,:2],goal[1:],atol=1e-12,rtol=0)
        np.testing.assert_allclose(h[3,-1,:2]+h[4,-1,:2],2*h[1,-1,:2],atol=1e-12)
        paths.append(h)
    return paths
def at(paths,p0,p):
    gap=p[:3]-p0[:3]
    a=np.stack([np.min(((h-gap)**2).sum(-1),axis=-1)for h in paths])
    return np.sqrt(np.partition(a,2,axis=0)[2])*1000
def trace(lib,mean,p,u,pred,horizon):
    path=templates(lib,mean,p[0,:3],pred)
    v=[]
    for k in range(0,min(len(u)-7,horizon+1),8):
        if np.any(u[k:k+8,6]>0):break
        if k:v.append((k,at(path,p[0,:3],p[k,:3])))
    return v
def top(a):
    return np.max(np.vstack([np.zeros(len(arms)),*[v for _,v in a]]),axis=0)
def study():
    check();verify('input.json');verify('native.json')
    meta=old.read('camera.json');tr=old.npget('actions.npz');aux=old.npget('training_targets.npz');full=old.npget('weights.npz')
    records=[];bounds={}
    for t in T:
        opts=meta[str(t)];ids=opts['train'];assert ids==sorted(ids)
        mat=[]
        for f in range(6):
            train=[e for j,e in enumerate(ids)if j%6!=f]
            part=dict(**opts);part['train']=train
            m=fit(part,tr,aux)
            lib,h=reference(train,tr,t)
            for e in ids[f::6]:
                assert e not in train
                k=f'e{e}_';p=tr[k+'pose'];u=tr[k+'cmd']
                feat=feature(tr[k+'grid'],tr[k+'init'],opts['camera'],m['sites'])
                y=output(m,feat[None])[0]
                a=trace(lib,m['mean'],p,u,y,h)
                v=top(a);mat.append(v)
                records.append(dict(e=e,t=t,fold=f,horizon=h,open_packets=len(a),**dict(zip(arms,v))))
        assert len(mat)==len(ids)
        limits=np.quantile(np.stack(mat),.9,axis=0,method='higher')
        assert (limits>0).all()
        lib,h=reference(ids,tr,t)
        np.testing.assert_allclose(model(t,full)['mean'],np.mean(np.stack([tr[f'e{i}_pose'][tr[f'e{i}_ix'],:2]for i in ids]),axis=0),atol=1e-7)
        bounds[str(t)]=dict(ids=ids,horizon=h,limits=limits)
        print('frozen',t,len(ids),h,np.round(limits,2))
    assert len(records)==len({x['e'] for x in records})==186
    table('route_crossfit.csv',records)
    files=take([F/n for n in ['route.py','route_read.py','route_protocol.md','route_crossfit.csv','input.json','native.json']]+[Z/n for n in ['fit.py','predict.py','training_targets.npz','actions.npz','camera.json','weights.npz','clean_outputs.npz']]+[G/'named_sites.json'])
    put('route_lock.json',dict(job=job(),tasks=bounds,files=files))
    print('PASS freeze',code('route_lock.json'))
if __name__=='__main__':study()