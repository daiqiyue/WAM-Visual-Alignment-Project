"""Regression for comparing in-memory NumPy packets against the saved JSON packet."""
import numpy as np,json
def as_saved(z):return json.loads(json.dumps(z,default=lambda a:a.tolist(),allow_nan=False))
def compare(prev,z):
    z=as_saved(z)
    for name in ['p','seed','raw','proposal','requested','info']:assert prev[name]==z[name],name
def test():
    old=dict(p=[0.,1.],seed=7,raw=[[.5,0]],proposal=[[.5,0]],requested=[[.01,.02]],info=dict(point=[1,2]))
    new=dict(old,p=np.array(old['p']),info=dict(point=np.array([1.,2.])))
    try:assert old['p']==new['p']
    except ValueError as ex:assert 'truth value of an array' in str(ex)
    else:raise AssertionError
    compare(old,new)
    for k in old:
        try:compare(old,dict(new,**{k:None}))
        except AssertionError as ex:assert str(ex)==k
        else:raise AssertionError
    print('PASS reproduce ambiguous truth, compare normalized JSON, reject all six changes')
if __name__=='__main__':test()
