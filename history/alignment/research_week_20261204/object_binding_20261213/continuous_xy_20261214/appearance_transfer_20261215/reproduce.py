"""Independent forward calculation from frozen grids, including alternative interpolation algebra."""
from geometry import *
import zipfile
from scipy.special import softmax
def sample(g,pose,c,xyz):
    r=Rotation.from_rotvec(pose[3:6]).as_matrix()
    feat=[]
    for i,tag in enumerate(['external','wrist']):
        v=c[tag]
        if i:
            rot=r@v['hand_to_camera_rotation'];o=pose[:3]+r@v['grip_to_camera_in_hand']
        else:rot=v['world_rotation'];o=v['world_xyz']
        p=(xyz-o)@rot
        uv=.5-.5*p[:,:2]/np.maximum(-p[:,2:3],1.e-10)/np.tan(np.pi*v['fovy']/360)
        valid=(p[:,2]<0)&(uv>=0).all(1)&(uv<1).all(1)
        xy=np.clip(14*uv-.5,0,13);base=np.floor(xy).astype(int);z=xy-base
        out=np.zeros((len(xyz),32))
        for y,x in itertools.product((0,1),repeat=2):
            w=(z[:,0] if x else 1-z[:,0])*(z[:,1] if y else 1-z[:,1])
            out+=g[i,np.minimum(base[:,1]+y,13),np.minimum(base[:,0]+x,13)]*w[:,None]
        out[~valid]=0
        feat.append(out)
    return np.hstack(feat)
def infer(t,f,batch,poses,heads,kernels,coef):
    d=heads['models'][f'{t}:{f}'];ori=d['heads']['original']
    n=len(batch)
    original=np.broadcast_to(np.array([r['mean']for r in ori]),(n,len(ori),3)).copy()
    eq=original.copy();cont=eq.copy();kernel=eq.copy()
    for i,h in enumerate(ori):
        if h['fixed']:continue
        pos=np.array(h['points']);xy=pos[:,:2]*1000
        x=np.stack([sample(g,v,d['camera'],pos)for g,v in zip(batch,poses)])
        kv=f'{t}:{f}:{i}_'
        prior=np.array(h['prior'])
        diag=x.reshape(n,-1)@kernels[kv+'w']+kernels[kv+'b']
        centered=x-x.mean(axis=1,keepdims=True)
        ps=[]
        for a,Y in [('equal',eq),('original',original)]:
            q=d['heads'][a][i]['dino']
            p=softmax((centered/q['scale'])@q['weights']+np.log(prior),axis=1)
            Y[:,i,:]=p@pos
            ps.append(p)
        loc=(eq[:,i,:2]+original[:,i,:2])*500
        diff=(original[:,i,:2]-eq[:,i,:2])*1000
        offset=prior@xy-loc
        peak=[];skew=[];var=[];proj=[]
        for p in ps:
            center=p@xy;delta=xy[None]-center[:,None]
            rad=(delta*delta).sum(2);scale=(p*rad).sum(1)
            proj.append(np.einsum('ij,ijk,ij->ik',p,delta,(delta*offset[:,None]).sum(2))/scale[:,None])
            skew.append(((rad*p)[:,:,None]*delta).sum(1)/scale[:,None])
            peak.append(xy[p.argmax(axis=1)]-loc);var.append(scale)
        a=np.stack([diag-loc,offset,np.mean(peak,0),np.mean(skew,0),diff,np.mean(proj,0),np.log(var[0]/var[1])[:,None]*diff],axis=-1)
        cont[:,i,:2]=(loc+np.clip(a*.2,-4,4)@coef)*.001
        kernel[:,i,:2]=diag*.001
    cont[:,:,2]=kernel[:,:,2]=eq[:,:,2]
    return (eq,cont,kernel),original
def run():
    cpu()
    bank,meta=sources()
    base=D if (D/'heads.json.gz').exists()else D.parents[1]/'site_value_20261214'
    locked=read('route_lock2.json')
    for k in ['heads.json.gz','kernel.npz','coefficients.json']:
        assert hashfile(base/k)==next(v for name,v in locked.items()if Path(name).name==k)
    h=json.loads(gzip.decompress((base/'heads.json.gz').read_bytes()))
    weights=np.array(json.loads((base/'coefficients.json').read_text())['residual'][0])
    with np.load(base/'kernel.npz')as f:kernels={k:f[k] for k in f}
    cases=read('routes.json.gz');sig=read('feature_map.json')['grids']
    err=0.;menus=0;neutral=[];reference=[];largest=0.
    with zipfile.ZipFile(D/'xy_features.zip')as z:
        for t in T:
            items=[r for r in cases if r['t']==t]
            b=[];poses=[]
            for r in items:
                name=f"features/{r['seed']}.npz"
                raw=z.read(name)
                assert hashlib.sha256(raw).hexdigest()==sig.pop(name)
                with np.load(io.BytesIO(raw))as g:b.extend(g['grid'])
                poses.extend([np.array(r['pose'])]*4)
            assert len(b)==512
            x=meta[str(t)]
            for f in range(2):
                lib=x['folds'][f]['motion'];score=x['history'][f]
                assert set(lib).isdisjoint(x['folds'][f]['location'])
                pred,orig=infer(t,f,b,poses,h,kernels,weights)
                for j,v in enumerate(poses):
                    i=j//4;q=items[i];idx=12*f+3*(j%4);routes=q['routes'][idx:idx+3]
                    def rank(k):
                        entry=bank[k];d=orig[j]-v[:3]-entry['points']+entry['pose'][0,:3]
                        a=(Rotation.from_rotvec(v[3:6])*Rotation.from_rotvec(entry['pose'][0,3:6]).inv()).magnitude()
                        return np.mean((d*d).sum(1))+.01*a*a,k
                    nearest=sorted(lib,key=rank)[:6]
                    donor=max(nearest,key=lambda k:Fraction(score[str(k)][0]+1,score[str(k)][1]+2))
                    for k,u in enumerate(routes):
                        assert nearest==u['menu'] and donor==u['donor']
                        err=max(err,float(np.max(abs(np.array(u['xyz'])-pred[k][j]))))
                    menus+=1
                    reference.append(dict(seed=q['seed'],index=4*f+j%4,original=orig[j].tolist()))
            print('independent positions',t,err,menus)
    assert not sig and menus==6144 and err<1e-9
    put('reference_coordinates.json.gz',reference)
    put('reconstruction.json',dict(decisions=menus,max_m=err,positions=menus*3,reference=hashfile('reference_coordinates.json.gz')))
    print('PASS all 6144 reference choices and 18432 proposed layouts',err)
if __name__=='__main__':run()
