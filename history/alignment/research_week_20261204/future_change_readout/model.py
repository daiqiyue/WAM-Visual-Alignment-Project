"""Predict clean expert corrections through a shared rank-limited visual state."""
import numpy as np
from scipy.linalg import solve_triangular

ARMS=('action_only','future_change','shuffled_change')
RANK=12
RIDGE=0.01


def inputs(task,pose,native,visual):
    n=len(task)
    return np.column_stack((np.eye(10)[task],pose,native.reshape(n,-1),visual)).astype('float64')


def command(params,x,native):
    code=((x-params['x_mean'])/params['x_scale'])@params['encoder']
    residual=code@params['action_decoder']+params['action_mean']
    output=np.clip(native+residual.reshape(-1,8,7),-1,1)
    output[:,:,6]=output[:,:,6]>=.5
    return output,code


def permute(task,phase,episode):
    donor=np.arange(len(task))
    for t in np.unique(task):
        for p in np.unique(phase):
            ids=np.flatnonzero((task==t)&(phase==p))
            order=ids[np.argsort(episode[ids],kind='stable')]
            largest=np.unique(episode[ids],return_counts=True)[1].max()
            assert largest*2<=len(order)
            donor[order]=np.roll(order,largest)
    assert sorted(donor.tolist())==list(range(len(episode))) and np.all(episode[donor]!=episode)
    assert np.all(task[donor]==task) and np.all(phase[donor]==phase)
    return donor


def fit(x,residual,target,episode,with_teacher):
    _,counts=np.unique(episode,return_counts=True)
    episodes,index=np.unique(episode,return_inverse=True)
    weight=len(x)/(len(episodes)*counts[index])
    mean=lambda a:np.average(a,axis=0,weights=weight)
    xm=mean(x)
    widths=[10,8,56,x.shape[1]-74]
    scale=np.maximum(np.sqrt(mean((x-xm)**2)),1e-5)*np.repeat(np.sqrt(widths),widths)
    design=(x-xm)/scale
    rm=mean(residual)
    y=residual-rm
    # Equal aggregate training energy for translation, rotation and binary gripper.
    labels=np.tile([0,0,0,1,1,1,2],8)
    yscale=np.ones(y.shape[1])
    for group in range(3):
        cols=labels==group
        yscale[cols]=max(1e-5,np.sqrt(mean(np.sum(y[:,cols]**2,axis=1))))
    tm=mean(target)
    centered=target-tm
    tscale=max(1e-6,np.sqrt(mean(np.sum(centered**2,axis=1))/3))
    response=y/yscale
    if with_teacher:
        response=np.column_stack((response,centered/tscale))
    weighted=weight[:,None]*design
    L=np.linalg.cholesky(design.T@weighted+RIDGE*len(x)*np.eye(design.shape[1]))
    whitened=solve_triangular(L,weighted.T@response,lower=True)
    left,sv,right=np.linalg.svd(whitened,full_matrices=False)
    encoder=solve_triangular(L.T,left[:,:RANK],lower=False)
    decode=(sv[:RANK,None]*right[:RANK,:56])*yscale
    return dict(x_mean=xm,x_scale=scale,encoder=encoder,action_decoder=decode,action_mean=rm)


def error(pred,expert):
    d=np.abs(pred-expert)
    components=np.column_stack((d[:,:,:3].mean((1,2)),d[:,:,3:6].mean((1,2)),d[:,:,6].mean(1)))
    return np.column_stack((components.mean(1),components))
