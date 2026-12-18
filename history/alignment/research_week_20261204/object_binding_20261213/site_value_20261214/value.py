"""Signed coefficients for a physical site. No query truth enters predict()."""
from support import *
import former
PUBLIC=('wrist','xy','no_kernel','kernel','size','main','zero')
SCORES=PUBLIC[:5]+('truth',)
ALL=PUBLIC+('truth',)
def transport(b):
    path=b['pose'][:min(520,len(b['cmd'])):8,:2]
    a=np.vstack([path[0],b['points'][:,:2]])
    w=(1.e-4+((path[:,None]-a[None])**2).sum(-1))**-1.5
    return (w/w.sum(1,keepdims=True))[:,1:]
def project(groups,W,d,u):
    dsite=np.stack([W[:,g]@d[g] for g in groups])
    return np.einsum('mji,ji->m',dsite,W@u)/len(W)
def local(groups,d,u):
    return np.array([np.sum(d[g]*u[g])/len(g) for g in groups])
def base(r,op):
    t=r['t'];a=np.array(r['equal']);b=np.array(r['orig'])
    return op.group(t),transport(op.bank[r['donor']]),(b-a)[:,:2]*1000,(a+b)[:,:2]*500
def vectors(r,op,c):
    g,w,d,m=base(r,op)
    h=np.clip(r['feat']/5,-4,4)
    u=h@np.array(c[0]);v=h@np.array(c[1])
    assert c[1][0]==0.
    z=dict(wrist=project(g,w,d,u),xy=local(g,d,u),
           no_kernel=project(g,w,d,v),kernel=project(g,w,d,r['feat'][:,:,0]),
           size=local(g,d,d))
    assert np.allclose(z['wrist'],-project(g,w,-d,u),rtol=0,atol=1e-12)
    assert not project(g,w,0*d,u).any()
    return z,u
def ceiling(r,op,y,verify=False):
    g,w,d,m=base(r,op)
    u=np.array(y)[:,:2]*1000-m
    z=project(g,w,d,u)
    if verify:
        x=signs(len(g));Y=[]
        for mask in x:
            tmp=u.copy()
            for p,v in zip(g,mask):tmp[p]-=v*d[p]/2
            Y.append(-((w@tmp)**2).sum()/len(w))
        assert max(abs(z-np.array(Y)@x/len(Y)))<1e-8
    return z,local(g,d,u)
def old(r,op):
    t=r['t']
    return former.features(t,op.group(t),op.h['targets'][str(t)],r['equal'],r['orig'],r['pose'],op.bank[r['donor']])
def scale(z):return np.clip(z/25,-4,4)
def calibrated(z,h):return np.clip(scale(z)*h,-.5,.5)
def coef(y,m):
    x=signs(m);assert len(y)==len(x)
    return np.asarray(y)@x/len(y)
def predict(r,op,model,legacy):
    assert not set(r)&{'truth','y','hit','goals','outcomes'}
    z,u=vectors(r,op,model['residual'])
    F,G=old(r,op)
    p={k:calibrated(v,model['slope'][k])for k,v in z.items()}
    p['main']=F@np.array(legacy[0]);p['zero']=np.zeros(len(F))
    choices,_,_=former.predict(F,G,legacy)
    assert choose(p['main'])==choices['main']
    return dict(id=r['id'],p=p,z=z,u=u,choices=choices)
def fit_slopes(samples):
    a={};info={}
    for k in SCORES:
        dot=sum(w*(scale(z[k])@v)for w,z,v in samples)
        ss=sum(w*(scale(z[k])@scale(z[k]))for w,z,v in samples)
        assert ss>0
        a[k]=dot/ss if k=='size' else max(0,dot/ss)
        info[k]=[dot,ss]
    return a,info
