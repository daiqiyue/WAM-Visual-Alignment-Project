"""Descriptive paired resampling over crossed training-seed and task factors."""
import numpy as np

def crossed_rates(numerators,denominators,seed_draws,task_draws):
    n=np.asarray(numerators,dtype=float);d=np.asarray(denominators,dtype=float)
    assert n.shape==d.shape and n.ndim==2 and np.all(d>0)
    s=np.asarray(seed_draws);t=np.asarray(task_draws)
    assert s.ndim==t.ndim==2 and s.shape[0]==t.shape[0]
    numer=n[s[:,:,None],t[:,None,:]].sum(axis=(1,2))
    denom=d[s[:,:,None],t[:,None,:]].sum(axis=(1,2))
    return numer/denom

def check_math():
    rng=np.random.default_rng(20261109);s=rng.integers(0,3,(100,3));t=rng.integers(0,10,(100,10));d=np.ones((3,10))
    assert np.array_equal(crossed_rates(np.zeros_like(d),d,s,t),np.zeros(100))
    assert np.array_equal(crossed_rates(d,d,s,t),np.ones(100))
    a=np.arange(30).reshape(3,10)%3-1
    actual=crossed_rates(a,d,s,t)
    expected=np.array([sum(float(a[si,ti]) for si in sd for ti in td)/30 for sd,td in zip(s,t)])
    assert np.array_equal(actual,expected)
    return dict(paired_zero_exact=True,constant_gain_exact=True,crossed_duplicate_index_manual_enumeration_exact=True)
