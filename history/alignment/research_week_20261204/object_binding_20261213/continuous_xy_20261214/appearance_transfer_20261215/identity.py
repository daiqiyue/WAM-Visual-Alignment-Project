from study import *
import numpy as np
from geometry import displacement,digest
M=D/'swap'
cpu()
p=read(M/'proposals.json.gz')
orig={z['seed']:z for z in read('routes.json.gz')}
assert read(M/'ready.json')['proposals']==sha(M/'proposals.json.gz')
verify(read(M/'lock.json'))
mx=0.;n=0
for z in p:
    u=orig[z['seed']]
    assert dict(z,routes=None)==dict(u,routes=None)
    other=orig[z['seed']+(1 if z['seed']%2==0 else -1)]
    for i,r in enumerate(z['routes']):
        a,b=other['routes'][3*i+1:3*i+3];k=u['routes'][3*i+2]
        true=np.array(k['xyz'])+(np.array(a['xyz'])-np.array(b['xyz']))
        np.testing.assert_array_equal(true,r['xyz'])
        assert k['donor']==r['donor'] and k['menu']==r['menu'] and r['source']==other['seed']
        assert r['field']==digest(displacement(k['donor'],np.array(z['pose']),true))
        n+=1
assert len(orig)==len(p)==768 and n==6144
save(M/'preflight.json',dict(proposals=sha(M/'proposals.json.gz'),test=sha(D/'identity.py'),positions=n,exact=True))
print('PASS serialized xyz, control and motion equality',n)
