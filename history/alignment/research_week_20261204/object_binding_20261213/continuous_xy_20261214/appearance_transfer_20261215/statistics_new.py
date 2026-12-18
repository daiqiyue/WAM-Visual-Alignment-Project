"""Paired outcome computation over all 32 locked appearance blocks. No visual fitting."""
from estimand import *
from scipy.stats import t as student
R=32
def summarize(scores):
    # shape [block, task, start, fit, condition, arm]
    assert scores.shape==(32,6,4,2,4,2) and set(np.unique(scores)).issubset({0,1})
    v=scores.astype(float)
    edited=v[:,:,:,:,1:].mean(4,keepdims=True)
    allparts=np.concatenate((v,edited,edited-v[:,:,:,:,:1]),axis=4)
    diff=(allparts[...,0]-allparts[...,1])*100
    means=diff.mean((1,2,3))
    bytask=diff.mean((0,2,3))
    byfit=diff.mean((0,1,2))
    effect=means.mean(0)
    sampler=np.random.default_rng(15122695).integers(R,size=(20000,R))
    boot=means[sampler].mean(1)
    lower,upper=np.percentile(boot,[2.5,97.5],axis=0)
    half=student.ppf(.975,R-1)*means.std(0,ddof=1)/np.sqrt(R)
    result=[]
    for j,p in enumerate(V):
        d=effect[j];loo=(effect[j]*32-means[:,j])/31;lot=(effect[j]*6-bytask[:,j])/5
        r=dict(part=p,n='',continuous='',kernel='',wins='',losses='',both='',neither='',pp=d,lower=lower[j],upper=upper[j],t_low=d-half[j],t_high=d+half[j],
               loo_block_min=loo.min(),loo_block_max=loo.max(),loo_task_min=lot.min(),loo_task_max=lot.max(),
               pos_blocks=int((means[:,j]>1e-9).sum()),neg_blocks=int((means[:,j]<-1.e-9).sum()),pos_tasks=int((bytask[:,j]>1e-9).sum()),neg_tasks=int((bytask[:,j]<-1e-9).sum()),fit0=byfit[0,j],fit1=byfit[1,j])
        if j<5:
            u=v[...,j,:] if j<4 else v[...,1:,:]
            a,b=[u[...,k]==1 for k in [0,1]]
            r.update(n=int(a.size),continuous=int(a.sum()),kernel=int(b.sum()),wins=int((a&~b).sum()),losses=int((b&~a).sum()),both=int((b&a).sum()),neither=int((~a&~b).sum()))
            assert abs(d-(r['wins']-r['losses'])*100/r['n'])<1e-10
        result.append(r)
    assert abs(effect[4]-effect[0]-effect[5])<1.e-9
    return result,means,bytask
def test():
    z=np.zeros((32,6,4,2,4,2),dtype=int)
    z[:,:,:,0,0,0]=1;z[:16,:,:,:,1:,0]=1
    y,t,_=summarize(z)
    assert abs(y[5]['pp'])<1.e-12 and y[5]['lower']<0<y[5]['upper'] and y[4]['wins']==2304
    assert y[0]['pp']==50 and y[0]['lower']==y[0]['upper']==50
    assert np.all(t[:16,5]==50)and np.all(t[16:,5]==-50)
    z[...,1]=z[...,0]
    assert all(r['pp']==r['lower']==r['upper']==0 for r in summarize(z)[0])
    print('PASS synthetic sign and grouping')
def tensor():
    y=np.full((32,6,4,2,4,2),-1,dtype=int)
    for row in rows('rollouts.csv.gz'):
        t=int(row['task']);s=int(row['seed'])-1215040000-1000*t
        k=(s//4,T.index(t),s%4,int(row['fold']),V.index(row['view']),A[1:].index(row['arm']))
        assert 0<=s<128 and y[k]<0 and int(row['success'])==int('0' not in row['goals'])
        y[k]=int(row['success'])
    assert y.min()==0 and y.max()==1
    return y
def run():
    cpu()
    ver=read('verification.json')
    assert ver['trials']==12288 and ver['replays']==12 and ver['max_command_error']<1e-8
    assert all(hashfile(k)==v for k,v in ver['files'].items())
    y=tensor()
    r,b,t=summarize(y)
    for key,values,idx in [('block',b,list(range(32))),('task',t,T)]:
        take=0 if key=='block'else 1
        stats=[]
        for i,k in enumerate(idx):
            sl=np.take(y,i,axis=take)
            for j,p in enumerate(V):
                counts=dict(n='',continuous='',kernel='',wins='',losses='')
                if j<5:
                    a=(sl[...,j,:]if j<4 else sl[...,1:,:]).reshape(-1,2)
                    counts=dict(n=len(a),continuous=a[:,0].sum(),kernel=a[:,1].sum(),wins=(a[:,0]>a[:,1]).sum(),losses=(a[:,0]<a[:,1]).sum())
                stats.append({key:k,'part':p,**counts,'pp':values[i,j]})
        table(f'by_{key}.csv',stats)
    table('contrasts.csv',r)
    decision=dict(primary=r[5],edited=r[4],clean=r[0],criterion=bool(r[5]['lower']>0 and r[4]['lower']>0),trials=int(y.size),starts=768,blocks=32)
    put('findings.json',decision)
    print('PASS statistics 32 locked blocks')
if __name__=='__main__':
    import sys
    cpu();test()
    if len(sys.argv)==1:run()
