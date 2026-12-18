"""Continuous centered-input norm-ball least squares; not a BF16 operator bound."""
import numpy as np


def solve(weight,bias,targets,radius2=None):
    weight=np.asarray(weight,dtype=np.float64)
    bias=np.asarray(bias,dtype=np.float64)
    targets=np.asarray(targets,dtype=np.float64)
    m,n=weight.shape
    assert bias.shape==(m,) and targets.ndim==2 and targets.shape[1]==m
    radius2=float(n if radius2 is None else radius2)
    a=weight-weight.mean(axis=1,keepdims=True)
    eigen,u=np.linalg.eigh(a@a.T)
    assert eigen.min()>=-1e-10*max(1.,float(eigen.max()))
    eigen=np.maximum(eigen,0.)
    c=(targets-bias)@u
    c2=c*c
    def norm2(mu):
        denominator=(eigen[None,:]+mu[:,None])**2
        return np.divide(c2*eigen[None,:],denominator,
                         out=np.zeros_like(c2),where=denominator>0).sum(axis=1)
    zero=np.zeros(len(targets))
    required=norm2(zero)
    active=required>radius2
    lo=np.zeros(len(targets))
    hi=np.full(len(targets),max(1.,float(eigen.max())))
    for _ in range(128):
        outside=active & (norm2(hi)>radius2)
        if not outside.any():
            break
        hi[outside]*=2
    else:
        raise RuntimeError('Could not bracket norm-constrained solution')
    for _ in range(72):
        mid=(lo+hi)/2
        outside=norm2(mid)>radius2
        lo=np.where(active & outside,mid,lo)
        hi=np.where(active & ~outside,mid,hi)
    mu=np.where(active,(lo+hi)/2,0.)
    denominator=eigen[None,:]+mu[:,None]
    residual_fraction=np.divide(mu[:,None],denominator,out=np.ones_like(c),where=denominator>0)
    floor=(c2*residual_fraction**2).sum(axis=1)/m
    coordinates=np.divide(c,denominator,out=np.zeros_like(c),where=denominator>0)
    z=(coordinates@u.T)@a
    direct=((z@weight.T+bias-targets)**2).mean(axis=1)
    assert np.allclose(direct,floor,rtol=1e-7,atol=1e-9)
    assert np.max(np.abs(z.mean(axis=1)))<1e-7
    achieved=(z*z).sum(axis=1)
    assert np.all(achieved<=radius2*(1+1e-7))
    assert np.allclose(achieved[active],radius2,rtol=1e-7,atol=1e-7)
    return dict(floor=floor,required_norm2=required,active=active,dual=mu,
                achieved_norm2=achieved,eigenvalues=eigen,z=z)


def numerical_checks():
    from scipy.optimize import minimize
    w=np.array([[1.,0.,0.],[0.,1.,0.]])
    b=np.array([.1,-.2])
    y=np.array([[.2,.1],[5.,4.]])
    solved=solve(w,b,y)
    comparisons=[]
    for i,target in enumerate(y):
        objective=lambda z:np.mean((w@z+b-target)**2)
        value=minimize(objective,np.zeros(3),method='SLSQP',
            constraints=[dict(type='eq',fun=lambda z:z.sum()),
                         dict(type='ineq',fun=lambda z:3.-z@z)],
            options=dict(ftol=1e-12,maxiter=1000))
        assert value.success and abs(value.fun-solved['floor'][i])<1e-8
        comparisons.append(dict(target=target.tolist(),spectral_floor=float(solved['floor'][i]),
                                independent_SLSQP=float(value.fun)))
    assert not solved['active'][0] and solved['active'][1]
    zero=solve(np.zeros((2,3)),np.zeros(2),np.ones((1,2)))
    assert zero['floor'][0]==1.
    return dict(passed=True,feasible_and_infeasible=comparisons,zero_rank_case=True)
