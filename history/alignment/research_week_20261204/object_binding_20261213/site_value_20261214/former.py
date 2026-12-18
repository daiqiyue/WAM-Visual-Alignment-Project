"""Exhaustive two-source assignment with matched Walsh projections. NumPy only."""
import numpy as np
from itertools import combinations
from functools import lru_cache
T=(0,1,4,5,6,7)
dims={t:4 if t==0 else 3 for t in T}
sites=[(t,a)for t in T for a in range(dims[t])]
pairs=[(t,a,b)for t in T for a,b in combinations(range(dims[t]),2)]
methods=['equal','original','whole','main','pair']
@lru_cache(None)
def signs(m):
    x=(((np.arange(1<<m)[:,None]>>np.arange(m))&1)*2-1).astype(float)
    y=np.stack([x[:,a]*x[:,b]for a,b in combinations(range(m),2)],axis=1)
    w=np.column_stack([np.ones(len(x)),x,y])
    assert np.array_equal(w.T@w,len(x)*np.eye(w.shape[1]))
    return x,y
def features(t,groups,targets,equal,original,pose,b):
    """All geometry is available at the initial decision. The stored demo belongs to training."""
    e=np.asarray(equal)[:,:2];o=np.asarray(original)[:,:2]
    src=b['points'][:,:2];anchor=np.vstack([b['pose'][0,:2],src])
    W=(.01**2+np.sum((b['pose'][:min(520,len(b['cmd'])):8,None,:2]-anchor[None])**2,-1))**-1.5
    W=W[:,1:]/W.sum(1,keepdims=True)
    w=np.stack([W[:,p].sum(1)for p in groups])
    center=src+np.array(pose)[:2]-anchor[0]
    d=1000*np.stack([(o[p]-e[p]).mean(0)for p in groups])
    h=1000*np.stack([((o[p]+e[p])*.5-center[p]).mean(0)for p in groups])
    c=lambda x:np.clip(x,-2.,2.)
    size=c(np.linalg.norm(d,axis=1)/5)
    F=[];G=[]
    for i in range(len(groups)):
        v=np.r_[c(d[i]/5),size[i],c(h[i]/20),c(np.linalg.norm(h[i])/20),c(d[i]@h[i]/100),2*np.sqrt(np.mean(w[i]**2)),2*w[i].mean()]
        assert len(v)==9
        flag=float(i<2)
        F.append(np.r_[1,flag,[int(k==(t,i)) for k in sites],v,flag*v])
    for i,j in combinations(range(len(groups)),2):
        shared=any((a in groups[i] and b0 in groups[j])or (b0 in groups[i] and a in groups[j])for a,b0 in targets)
        dot=c(d[i]@d[j]/25);cs=w[i]@w[j]/(np.linalg.norm(w[i])*np.linalg.norm(w[j]))
        cross=c((d[i,0]*d[j,1]-d[i,1]*d[j,0])/25)
        G.append(np.r_[1,(int(i<2)+int(j<2))/2,int(shared),[int(k==(t,i,j))for k in pairs],size[i]*size[j],dot,cross,4*np.mean(w[i]*w[j]),cs,cs*dot])
    F,G=np.stack(F),np.stack(G);assert F.shape[1]==39 and G.shape[1]==30
    assert np.isfinite(F).all() and np.isfinite(G).all()
    return F,G
def select(score,ids=None):
    order=range(len(score)) if ids is None else ids
    best=max(score[i]for i in order)
    return int(min((int(i)for i in order if score[i]>=best-1e-12),key=lambda i:(i.bit_count(),i)))
def predict(F,G,beta):
    x,y=signs(len(F));first=x@F@np.array(beta[0])
    second=y@G@np.array(beta[1])
    assert abs(first.mean())<1e-12 and abs(second.mean())<1e-12
    last=len(first)-1
    return dict(equal=0,original=last,whole=select(first,[0,last]),main=select(first),pair=select(first+second)),first,second
def recover(examples):
    designs=[[],[]];targets=[[],[]]
    dm=[];dy=[]
    for F,G,out in examples:
        x,y=signs(len(F));n=len(x)
        out=np.asarray(out,dtype=float)
        for i,(B,u)in enumerate([(F,x),(G,y)]):
            designs[i].append(B);targets[i].append(out@u/n)
        dm.append(np.column_stack([x@F,y@G])*np.sqrt(.5/n))
        dy.append((out-out.mean())*np.sqrt(.5/n))
    beta=[]
    for i in [0,1]:
        H,v=np.vstack(designs[i]),np.concatenate(targets[i])
        beta.append(np.linalg.solve(.5*H.T@H+10*np.eye(H.shape[1]),.5*H.T@v).tolist())
    mat,vec=np.vstack(dm),np.concatenate(dy)
    p=mat.shape[1];mart=np.r_[mat,np.sqrt(10)*np.eye(p)]
    batch=np.linalg.lstsq(mart,np.r_[vec,np.zeros(p)],rcond=None)[0]
    gap=float(np.max(np.abs(batch-np.concatenate(beta))))
    off=float(np.max(np.abs(mat[:,:39].T@mat[:,39:])))
    assert max(gap,off)<1e-10
    for bs in [0,1]:assert np.isfinite(beta[bs]).all()
    return beta,dict(direct_gap=gap,orthogonality=off,counts=[len(v)for v in targets],main_rows=len(np.vstack(designs[0])),pairs=len(np.vstack(designs[1])))
def sanity():
    for m in [3,4]:
        X,Y=signs(m);F=np.eye(m);G=np.eye(len(Y.T))
        a=np.arange(m)+1.;q=np.arange(len(G))+.7
        b,z,u=predict(F,G,[a,q])
        assert b['main']==(1<<m)-1 and b['pair']==b['main']
        b,_,_=predict(F,G,[a*0,q*0]);assert b['pair']==b['whole']==b['main']==0
        q[0]=-200
        b,_,_=predict(F,G,[a,q]);assert b['pair']!=b['main']
if __name__=='__main__':sanity();print('PASS mask ties and interaction unit checks')
