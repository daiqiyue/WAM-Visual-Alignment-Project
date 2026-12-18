"""Audit and summarize the directional probe from only its saved action tensors."""
import numpy as np
def compute(z,frames):
    base=z['base'];arms=z['arms'];s=z['scale'];h=z['w'].cumsum()[::-1]
    assert base.shape==(84,4,8,7) and arms.shape==(84,2,4,4,8,7)
    assert np.allclose(s[:2],.9375)
    assert np.isfinite(arms).all() and np.all(arms[:,:,:,0]==base[:,None,None,0])
    assert np.all(arms[:,1,:,1:3]==base[:,None,1:3])
    assert np.all(arms[:,0,:,1,:,2:]==base[:,None,1,:,2:])
    assert np.all(arms[:,1,:,-1,:,2:]==base[:,None,-1,:,2:])
    assert len(frames)==84 and all(frames[i]['e']==frames[i+1]['e'] and frames[i]['k']==0<frames[i+1]['k']for i in range(0,84,2))
    def project(tensor):
        return 1000.0*np.einsum('...ij,i->...j',tensor[...,:2].astype(float)*s[:2],h)
    def mat(a):
        return np.stack([(a[:,0]-a[:,1])/10.,(a[:,2]-a[:,3])/10.],axis=2)
    def delta(a,i):
        if i==4:return np.clip(a[...,3,:,:],-1,1).astype(float)-np.clip(base[:,None,3],-1,1)
        return a[...,i,:,:].astype(float)-base[:,None,i]
    def measures(A):
        op=np.linalg.svd(A,compute_uv=False)[:,0]
        gain=np.trace(A,axis1=1,axis2=2)/2
        return gain,op
    native=arms[:,0]
    latent=mat(project(delta(native,1)))
    dvel=mat(project(delta(native,2)))*.25
    assert np.isfinite(latent).all()
    request=np.eye(2)
    output=[];summary=[];metrics={}
    for route,idx,handoff in [('entered',1,0),('last_velocity',2,0),('third',3,0),('third_clipped',4,0),('fourth',3,1),('fourth_clipped',4,1)]:
        d=delta(arms[:,handoff],idx)
        a=project(d);matrices=mat(a)
        if idx==2:matrices=matrices*.25
        gain,op=measures(matrices)
        axis_norm=np.linalg.norm(a,axis=-1).mean(1)
        spatial=(np.mean((d[...,:2]*s[:2])**2,axis=(1,2,3)))**.5
        other=(np.mean((d[...,2:]*s[2:])**2,axis=(1,2,3)))**.5
        if idx==2:axis_norm*=.25;spatial*=.25;other*=.25
        metrics[route]=np.column_stack([gain,op,axis_norm,spatial,other])
        for i,r in enumerate(frames):
            m=matrices[i]
            output.append(dict(task=r['t'],episode=r['e'],frame=r['k'],seed=r['seed'],route=route,xx=m[0,0],xy=m[0,1],yx=m[1,0],yy=m[1,1],gain=gain[i],op=op[i],mm=axis_norm[i],xy_rms=spatial[i],other_rms=other[i]))
    ts=np.array([r['t']for r in frames[::2]])
    rng=np.random.default_rng(15122408)
    indices=np.column_stack([rng.choice(np.where(ts==t)[0],size=(20000,(ts==t).sum()))for t in sorted(set(ts))])
    assert indices.shape==(20000,42)
    for route,arr in metrics.items():
        arr=arr.reshape(42,2,-1)
        for label,m in [('initial',arr[:,0]),('approach',arr[:,1]),('both',arr.mean(1))]:
            est=m.mean(0)
            ci=np.quantile(m[indices,:2].mean(1),[.025,.975],axis=0)
            summary.append(dict(route=route,stratum=label,episodes=42,gain=est[0],lo=ci[0,0],hi=ci[1,0],op=est[1],op_lo=ci[0,1],op_hi=ci[1,1],mm=est[2],xy_rms=est[3],other_rms=est[4],negative=int((m[:,0]<0).sum())))
    residual=mat(project(delta(native,3)))-latent+dvel
    checks=dict(max_discretization_residual=float(abs(residual).max()),mean_discretization_residual=float(abs(residual).mean()),clipped_coordinates=int(np.sum(np.abs(arms[:,:,:,3,:,:2])>1)),n_coordinates=int(arms[:,:,:,3,:,:2].size),base_clipped=int(np.sum(np.abs(base[:,3,:,:2])>1)),max_entry_deviation=float(np.abs(latent-request).max()))
    return output,summary,checks
def main():
    import joint as j
    j.check()
    j.confirm('probe_pass.json')
    r,m,q=compute(j.db('probe_tensors.npz'),j.load0('probe_inputs.json')['frames'])
    j.table('response_detail.csv',r)
    j.table('response.csv',m)
    j.put('response.json',dict(job=j.job(),checks=q,files=j.keys(['probe_stats.py','probe_pass.json','response_detail.csv','response.csv'])))
    for row in m:
        if row['stratum']=='both':print(row)
    print('PASS',q)
if __name__=='__main__':main()