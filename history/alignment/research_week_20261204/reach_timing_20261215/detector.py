from tools0 import *
from scipy.optimize import minimize
from scipy.special import expit
def features(past,packet):
    assert packet.shape==(8,7)and len(past)%8==0 and np.max(packet[:,6])<0
    assert not np.any(past[:,6]>0)
    # Average action and its amplitude, both independent of task duration.
    x=packet[:,:6]
    z=past[-8:,:6]if len(past)else np.zeros((8,6))
    def block(v):
        m=v.mean(0)
        return np.r_[m,np.abs(v).mean(0),np.linalg.norm(m[:2]),np.linalg.norm(m[:3]),np.linalg.norm(m[3:]),np.linalg.norm(v[:,:3],axis=1).mean()]
    b,h,j,r=[block(k)for k in (z,x[:4],x[4:],x[-2:])]
    return np.r_[b,h,j,r,j-b,j-h,r-h],-np.abs(x[4:,:3]).mean()
def fit(rows):
    x=np.stack([r['x']for r in rows]);y=np.array([r['answer']for r in rows],float)
    m=x.mean(0);s=x.std(0).clip(.02);a=np.clip((x-m)/s,-4.,4.)
    a=np.column_stack([np.ones(len(a)),a,a*a])
    def objective(w):
        v=a@w
        return np.sum(np.logaddexp(0.,v)-v*y)+5.*(w[1:]@w[1:]),a.T@(expit(v)-y)+10.*np.r_[0.,w[1:]]
    z=minimize(objective,np.zeros(a.shape[1]),method='L-BFGS-B',jac=True,options=dict(maxiter=1000,ftol=1.e-12))
    assert z.success
    return dict(m=m,s=s,w=z.x)
def score(x,h):
    a=np.clip((x-np.asarray(h['m']))/h['s'],-4.,4.)
    return float(expit(np.r_[1.,a,a*a]@h['w']))
def clock(train):
    y={}
    for t in T:
        z=Counter(r['cl']//8 for r in train if r['t']==t)
        y[str(t)]=min(k for k,v in z.items()if v==max(z.values()))-1
    return y
def stream(u,t,h,record=False):
    first=dict(learned=None,speed=None,clock=None)
    trace=[]
    for k in range(0,len(u)-7,8):
        packet=u[k:k+8]
        if np.max(packet[:,6])>0:break
        v,d=features(u[:k],packet)
        p=score(v,h['detector'])
        hit=dict(learned=p>=h['learned'],speed=d>=h['speed'],clock=k//8==h['clock'][str(t)])
        for a in first:
            if first[a] is None and hit[a]:first[a]=k
        if record:trace.append((k,p,float(d)))
    return first,trace
def clean(part):
    assert part in ['train','validation']
    z=ar0('clean.npz')
    ret=[]
    for t in T:
        rr=sorted(int(r['e'])for r in csv0('demonstrations.csv')if int(r['t'])==t and r['split']==part)
        for j,e in enumerate(rr):
            u=z[f'e{e}_u'];cl=int(np.flatnonzero(u[:,6]>0)[0])
            assert cl>=8
            ret.append(dict(t=t,e=e,fold=j%6,cl=cl,u=u))
    assert len(ret)==(186 if part=='train'else 42)
    return ret
def make(train):
    data=[]
    for r in train:
        u=r['u']
        for k in range(0,r['cl']//8*8,8):
            x,d=features(u[:k],u[k:k+8])
            data.append(dict(e=r['e'],t=r['t'],fold=r['fold'],k=k,answer=int(k//8+1==r['cl']//8),x=x,speed=d))
    return data
def choose(pred,name):
    # At threshold v include all eligible predictions at v (inclusive).
    current={};best=(0,0,0,2.);order=sorted(pred,key=lambda x:-x[name])
    for v,items in itertools.groupby(order,lambda x:x[name]):
        for r in items:
            e=r['e']
            if e not in current or r['k']<current[e]['k']:current[e]=r
        good=sum(r['answer']for r in current.values());bad=len(current)-good
        best=max(best,(good-bad,good,-bad,float(v)))
    return best
def run():
    check();verify('sync.json');verify('input.json')
    tr=clean('train');data=make(tr)
    out=[]
    for fold in range(6):
        lib=[r for r in tr if r['fold']!=fold]
        a0=clock(lib)
        h=fit([r for r in data if r['fold']!=fold])
        for z in data:
            if z['fold']!=fold:continue
            out.append({**{k:v for k,v in z.items()if k!='x'},'learned':score(z['x'],h),'clock':int(z['k']//8==a0[str(z['t'])])})
    table('out_of_fold.csv',out)
    stats={a:choose(out,a)for a in ['learned','speed']}
    model={a:row[3]for a,row in stats.items()}
    model.update(train=sorted(v['e']for v in tr),clock=clock(tr),detector=fit(data),stats=stats,records=len(data),job=job(),files=take([F/n for n in ['sync.json','input.json','out_of_fold.csv','detector.py','protocol.md','score.py']]))
    put('frozen.json',model)
    print('PASS fit',stats,len(data),len(tr),code('frozen.json'))
if __name__=='__main__':run()