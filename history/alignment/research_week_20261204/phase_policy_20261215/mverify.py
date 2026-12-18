"""Separate mathematical reconstruction of all policy outputs and arm data."""
from mbase import *
from scipy.spatial.transform import Rotation
def arms_of(site,mu):
    x,y=site-mu
    z=x.copy();z[np.linalg.norm(x,axis=1)<=1.e-12]=[1.,0.]
    line=z*(np.sum(z*y,axis=1)/np.sum(z*z,axis=1))[:,None]
    w=z*np.sqrt(np.sum(y*y,axis=1)/np.sum(z*z,axis=1))[:,None]
    w[np.sum(z*y,axis=1)<0]*=-1
    assert abs((line*(y-line)).sum(-1)).max()<1.e-13
    return np.array([x,line,w,y])
def apply(theta,off,p):
    n=len(p);at=theta['xyz'][:n].copy()
    q=theta['alpha'][:n]
    at+=q[:,0:1]*(p[0,:3]-at[0])
    for j in range(4):at[:,:2]+=q[:,j+1:j+2]*off[j][None]
    R=Rotation.from_quat(theta['orientation'][:n]).as_matrix()
    obs=Rotation.from_rotvec(p[:,3:6]).as_matrix()
    dif=Rotation.from_matrix(R@np.swapaxes(obs,1,2)).as_rotvec()
    raw=theta['act'][:n].copy()
    raw[:,:3]+=5*(at-p[:,:3]);raw[:,3:6]+=.5*dif
    return np.clip(raw,-1,1),at,int((np.abs(raw[:,:6])>1).sum())
def run(scope):
    check();verify('model.json');verify('pilot.json')
    ident={'pilot':'pilot_lock.json','custom':'lock.json','plus':'plus_lock.json'}[scope]
    lock=verify(ident);sig=code(ident);spec=lock['cases']
    pilot=scope=='pilot';plus=scope=='plus'
    arms='A'if pilot else 'ALCB'
    inputs=ar('primitives.npz');models={t:{k[3:]:x for k,x in inputs.items()if k.startswith(f't{t}_')}for t in T}
    files=['pilot.npz']if pilot else [f'plus{j:02d}.npz'for j in range(13)]if plus else ['tech.npz']+[f'custom{j:02d}.npz'for j in range(16)]
    qd={r['id']:r for r in spec};assert len(qd)==len(spec)
    todo={(k,a)for k in qd for a in arms};assert len(todo)==dict(pilot=24,plus=624,custom=12288)[scope]
    if not pilot:
        y=ar('plus_input.npz'if plus else 'site_input.npz')['xy']
        for r,s in zip(spec,y):
            alt=arms_of(s,models[r['t']]['mean'])
            np.testing.assert_allclose(alt,r['offset'],atol=1e-13,rtol=0)
        assert len(y)==len(spec)
    if plus:
        first=npget('verified_starts.npz');second=npget(D0/'cohort.npz')
    if scope=='custom':
        previous={r['seed']+'_'+r['view']:r for r in ur('trial/paired.csv')}
        assert len(previous)==3072
    errors=[];moments=[];paired={};steps=0;outputs=[];jobs=[]
    for filename in files:
        raw=ar(filename);meta=json.loads(raw['meta'].tobytes());assert sig==meta['lock']
        pos=raw['p'];cmd=raw['u'];jobs.append(meta['job']);idx=0
        assert np.isfinite(pos).all() and np.isfinite(cmd).all()
        for r in meta['rows']:
            name=r['id'];a=r['arm'];n=r['n'];todo.remove((name,a))
            q=qd[name];assert r['initial']==q['initial'][0] and q['t']==r['task']
            m=models[q['t']];p=pos[idx:idx+n];u=cmd[idx:idx+n];idx+=n;steps+=n
            assert digest(p)==r['pose'] and digest(u)==r['cmd'] and len(m['act'])==r['cap']
            assert 0<n<=r['cap']and (n==r['cap']or r['hit']or r['done'])
            assert len(r['final'])==2+(r['task']==6)and bool(r['hit'])==all(r['final'])
            if plus:
                if q['panel']==1:np.testing.assert_array_equal(p[0,:3],first[name+'_wrist'][0])
                else:np.testing.assert_array_equal(p[0].astype(np.float32),second[name+'_p'][0])
            else:np.testing.assert_array_equal(p[0],q['pose'])
            shift=np.array(q['offset'][arms.index(a)])
            expected,path,clips=apply(m,shift,p)
            errors.append(float(abs(expected-u).max()));assert errors[-1]<1.e-10,(r,errors[-1])
            np.testing.assert_array_equal(m['act'][:n,6],u[:,6])
            for j,k in enumerate(m['ix']):
                if k<n:
                    anchor=m['mean'][j]+shift[j]
                    np.testing.assert_allclose(path[k,:2],anchor,atol=1.e-10,rtol=0)
                    err=float(np.linalg.norm(p[k,:2]-anchor)*1000)
                    moments.append(dict(case=name,arm=a,event=j,k=k,xy_error_mm=err,wrist_x=p[k,0],wrist_y=p[k,1],target_x=anchor[0],target_y=anchor[1]))
            group=q.get('view','clean')
            init=q['initial'][0];t=q['t']
            v=paired.setdefault(name,dict(case=name,t=t,initial=init,block=q.get('block',''),panel=q.get('panel',0),view=group))
            if scope=='custom':
                w=previous[name]
                assert int(w['t'])==t and int(w['block'])==q['block']and w['initial']==init
                v.update({k+'0':int(w[k])for k in 'ALB'})
            v[a]=r['hit'];v[a+'_steps']=n;v[a+'_goals']=''.join(map(str,r['final']))
            outputs.append(dict(case=name,arm=a,file=filename,offset=idx-n,n=n,cmd=r['cmd'],wrist=r['pose'],finish=r['terminal'],done=int(r['done']),clips=clips))
        assert idx==len(cmd)==len(pos)
    assert not todo and len(jobs)==len(set(jobs))
    if scope=='custom':
        for k,target in [('A0',1551),('L0',1592),('B0',1763)]:assert sum(r[k]for r in paired.values()if r['view']!='clean')==target
    if plus:assert len(set(r['initial']for r in paired.values()))==36
    outs=[scope+'_'+s+'.csv'for s in ('paired','events','tapes')]
    for f,d in zip(outs,[[paired[k]for k in qd],moments,outputs]):table(f,d)
    refs=local(ident,Path(__file__).name,*files,*outs)
    put(scope+'_audit.json',dict(files=refs,steps=steps,executions=len(outputs),inputs=len(spec),job=job(),children=jobs,worst=max(errors)))
    print('PASS reconstructed',scope,len(outputs),steps,max(errors))
if __name__=='__main__':run(sys.argv[1])