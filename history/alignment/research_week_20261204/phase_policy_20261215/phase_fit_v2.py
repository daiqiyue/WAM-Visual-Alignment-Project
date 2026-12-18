from mbase import *
from primitive import *
from scipy.spatial.transform import Slerp
def fit(data,ids):
    spans=[]
    for e in ids:
        k=f'e{e}_';ix=data[k+'ix']
        bounds=np.r_[0,ix,len(data[k+'cmd'])]
        assert np.all(np.diff(bounds)>0)
        spans.append(np.diff(bounds))
    lengths=np.round(np.median(spans,axis=0)).astype(int)
    idx=np.cumsum(lengths)[:-1]
    chunks=[]
    for e,s in zip(ids,spans):
        k=f'e{e}_';p=data[k+'pose'];u=data[k+'cmd']
        old_at=np.r_[0,np.cumsum(s)];new_at=np.r_[0,np.cumsum(lengths)]
        times=np.interp(np.arange(new_at[-1]+1),new_at,old_at)
        def interp(x,t):return np.stack([np.interp(t,np.arange(len(col)),col)for col in x.T],1)
        xyz=interp(p[:,:3],times[:-1])
        rot=Slerp(np.arange(len(p)),Rotation.from_rotvec(p[:,3:6]))(np.minimum(times[:-1],len(p)-1)).as_quat()
        # Signed controls are rates. Integrate between consecutive phase times.
        vel=np.diff(interp(np.vstack([np.zeros(6),u[:,:6].cumsum(0)]),times),axis=0)
        grip=u[np.floor(times[:-1]).astype(int),6]
        np.testing.assert_allclose(xyz[idx],p[data[k+'ix'],:3],rtol=0,atol=1.e-12)
        chunks.append((xyz,rot,vel,grip))
    x,r,v,g=map(np.stack,zip(*chunks))
    mean=x.mean(0);mat=np.einsum('nti,ntj->tij',r,r)
    orient=np.linalg.eigh(mat)[1][:,:,-1]
    act=np.column_stack([v.mean(0),np.where(g.sum(0)>0.,1.,-1.)])
    alpha=np.zeros((len(mean),5))
    for j,(a,b)in enumerate(zip(np.r_[0,idx[:-1]],idx)):
        dist=np.r_[0.,np.linalg.norm(np.diff(mean[a:b+1,:2],axis=0),axis=1).cumsum()]
        frac=dist/dist[-1]
        alpha[a:b+1,j]=1.-frac;alpha[a:b+1,j+1]=frac
    alpha[idx[-1]:,4]=1.
    np.testing.assert_allclose(alpha[np.r_[0,idx]],np.eye(5),atol=1.e-10)
    np.testing.assert_allclose(alpha.sum(1),1.)
    return dict(xyz=mean,orientation=orient,act=act,ix=idx,alpha=alpha,mean=mean[idx,:2])
def main():
    check()
    for key in ['inputs.json','fitted.json']:
        for k,v in old.read(key)['hashes'].items():assert old.sha(k)==v,k
    split=old.read('camera.json')
    tr=old.npget('actions.npz');w=old.npget('weights.npz')
    true_split=read(old.W/'dataset_split_v3.json')['episodes']
    out={};ids=[];details=[]
    for t in T:
        ix=split[str(t)]['train'];assert ix==sorted(r['episode_index']for r in true_split if r['task_index']==t and r['split']=='train')
        m=fit(tr,ix)
        np.testing.assert_allclose(m['mean'],w[f't{t}_mean'],atol=1e-13,rtol=0)
        # Canonical center used by both readouts, including exact zeros at static receivers.
        m['mean']=w[f't{t}_mean']
        ids+=ix;out.update({f't{t}_{k}':v for k,v in m.items()})
        row=dict(task=t,episodes=len(ix),duration=len(m['act']),events=' '.join(map(str,m['ix'])),transitions=' '.join(map(str,np.where(np.diff(m['act'][:,6]))[0]+1)),max_speed=float(abs(m['act'][:,:6]).max()))
        details.append(row);print(row)
    assert len(set(ids))==len(ids)==186
    table('primitives.csv',details);pack('primitives.npz',**out)
    files=local('run.sbatch','mbase.py','primitive.py','phase_fit_v2.py','primitives.csv','primitives.npz','protocol.md')
    files.update(take([Z/n for n in ['inputs.json','weights.npz','fitted.json','camera.json','actions.npz']]+[old.W/'dataset_split_v3.json']))
    put('model.json',dict(files=files,train=ids,job=job()))
    print('PASS trained',code('model.json'),len(ids))
if __name__=='__main__':main()