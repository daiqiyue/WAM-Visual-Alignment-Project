"""The policy takes proprioception, prior executed commands, a denoising estimate and image predictions."""
import numpy as np
ARMS='ALCB'
def targets(sites,mean):
    a,b=np.asarray(sites,dtype=np.float64)[:,::2]-mean[None,:,:2]
    n=np.linalg.norm(a,axis=1)
    v=np.divide(a,n[:,None],out=np.zeros_like(a),where=n[:,None]>1.e-12)
    v[n<=1.e-12]=[1.,0.]
    l=(b*v).sum(1,keepdims=True)
    return mean[None,:,:2]+np.stack([a,v*l,v*np.where(l<0,-1.,1.)*np.linalg.norm(b,axis=1,keepdims=True),b])
def guide(pose,past,proposal,centers,points,w):
    assert proposal.shape==(8,3) and past.ndim==2 and past.shape[1]==7
    old=np.zeros((7,3))
    if len(past):old[-min(7,len(past)):]=past[-7:,:3]
    x=np.vstack([old,proposal])
    forecast=np.asarray(pose[:3],dtype=np.float64)+np.array([x[7-j:15-j].sum(0)for j in range(8)]).T@w
    r2=((centers-forecast)**2).sum(-1)
    i=int(r2.argmin())
    strength=0. if len(past)and past[-1,6]>0 else .5*max(0.,1.-r2[i]/(.1**2))**2
    error=points[i]-forecast[:2]
    h=np.cumsum(w)[::-1]
    raw=np.outer(h/(h@h),error*strength)
    peak=float(np.max(np.linalg.norm(raw,axis=1)))
    command=raw*min(1.,.12/max(1e-15,peak))
    assert np.isfinite(command).all()
    return command,dict(forecast=forecast,point=points[i],slot=i,strength=float(strength),peak=peak)
def params(cal,t,sites):
    m=np.array(cal['params'][str(t)]['xyz'])[::2]
    return m,targets(sites,m),np.array(cal['w'])
