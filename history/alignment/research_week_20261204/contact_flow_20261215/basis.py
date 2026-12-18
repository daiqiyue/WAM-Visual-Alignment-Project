"""Endpoint cancellation versus within-block motion, on the already saved tensors."""
import numpy as np
from pathlib import Path
def sequence(z,frames):
    y0=z['base'].astype(float)
    yy=z['arms'].astype(float)
    w=z['w'].astype(float);h=w.cumsum()[::-1]
    impulse=np.array([[w[:n-i].sum()if n>i else 0. for i in range(8)]for n in range(1,9)])
    assert np.allclose(impulse[-1],h)
    sc=z['scale'][:2];assert np.allclose(sc,.9375)
    r=yy-y0[:,None,None,:,:,:]
    ds=np.array([[1.,0.],[-1.,0.],[0.,1.],[0.,-1.]])
    request=.005*ds[:,None,:]*h[:,None]/(h@h)
    norm=np.linalg.norm(request[0])
    rng=np.random.default_rng(15122410)
    tasks=np.array([x['t']for x in frames[::2]])
    ids=np.column_stack([rng.choice(np.where(tasks==t)[0],size=(20000,(tasks==t).sum()))for t in sorted(set(tasks))])
    out=[]
    for k,route in enumerate(['third','fourth']):
        change=(yy[:,k,:,3,:,:2].clip(-1,1)-y0[:,None,3,:,:2].clip(-1,1))*sc
        assert np.allclose(change,r[:,k,:,3,:,:2]*sc)
        path=1000.*np.einsum('ij,nbjd->nbid',impulse,change)
        proj=path[:,:,-1:, :]*.001*h[None,None,:,None]/(h@h)
        grip=np.logical_xor(yy[:,k,:,3,:,6]>=.5,y0[:,None,3,:,6]>=.5)
        def energy(x):return ((x/norm)**2).sum(axis=(-1,-2))
        vv=energy(change);shape=energy(change-proj);magnitude=energy(proj)
        np.testing.assert_allclose(vv,shape+magnitude,atol=1.e-12)
        if k==0:rounding=energy((r[:,0,:,1,:,:2]-.25*r[:,0,:,2,:,:2])*sc-change)
        dist=np.linalg.norm(path,axis=-1)
        for g in ['all',*sorted(set(tasks.tolist()))]:
            mask=np.repeat((tasks==g if g!='all'else np.ones(42,bool)),2)
            key=dict(route=route,task=g,episodes=int(mask.sum()//2),direction_frames=int(mask.sum()*4),grip_flips=int(grip[mask].sum()),decisions=int(grip[mask].size))
            for name,d,is_rms in [('xy_ratio',vv,True),('projected_ratio',magnitude,True),('orthogonal_ratio',shape,True),('peak_mm',dist.max(-1),False),('endpoint_mm',dist[:,:,-1],False),('identity_residual',rounding if k==0 else None,True)]:
                def post(x):return x**.5 if is_rms else x
                key[name]=post(d[mask].mean())if d is not None else ''
                lo=hi=''
                if g=='all'and d is not None:
                    m=d.reshape(42,8).mean(-1)
                    lo,hi=np.quantile(post(m[ids].mean(-1)),[.025,.975])
                key[name+'_lo']=lo;key[name+'_hi']=hi
            out.append(key)
    return out
def physical(root,loc):
    by={r['case']:r for r in loc if r['scope']=='approach'}
    rows=[]
    for tag in ['pilot',*map(str,range(12))]:
        with np.load(root/f'fork_{tag}.npz',allow_pickle=False)as z:
            for k in z.files:
                if not k.endswith('_B_approach'):continue
                c=k[:-len('_B_approach')];v=by[c]
                n=int(v['n'])
                path=z[k][:,1:n+1,:2]
                assert np.isfinite(path).all()
                for i,a in [(0,'guided'),(2,'direct'),(3,'xy')]:
                    d=np.linalg.norm(path[i]-path[1],axis=-1)*1000.
                    assert abs(float(v[a+'_mm'])-d[-1])<1.e-8
                    rows.append(dict(case=c,view=v['view'],arm=a,n=n,peak=d.max(),endpoint=d[-1],peak_at=int(d.argmax())+1))
    assert len(rows)==3*len(by)
    return rows
if __name__=='__main__':
    import joint as j
    import sys
    j.check()
    if sys.argv[1:]==['physical']:
        j.confirm('local_check.json')
        v=physical(j.F,j.data('local.csv'));j.table('within_block.csv',v)
        for k in ['guided','direct','xy']:
            r=[x for x in v if x['arm']==k]
            print(k,len(r),np.mean([x['peak']for x in r]),np.mean([x['endpoint']for x in r]))
        j.put('within_check.json',dict(job=j.job(),files=j.keys(['within_block.csv','local_check.json','basis.py','basis_plan.md'])))
    else:
        j.confirm('response.json')
        v=sequence(j.db('probe_tensors.npz'),j.load0('probe_inputs.json')['frames'])
        j.table('sequence.csv',v)
        j.put('sequence_check.json',dict(job=j.job(),files=j.keys(['basis.py','basis_plan.md','sequence.csv','response.json'])))
        for r in v:
            if r['task']=='all':print(r)
