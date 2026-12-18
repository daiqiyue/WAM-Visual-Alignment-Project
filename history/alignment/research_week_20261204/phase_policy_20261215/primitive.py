"""Controller functions. No data, simulator, outcome, file access or RNG."""
import numpy as np
from scipy.spatial.transform import Rotation
arms=('A','L','C','B')
def geometry(xy,mean):
    a,b=xy-mean
    scale=np.linalg.norm(a,axis=-1,keepdims=True)
    unit=np.divide(a,scale,out=np.zeros_like(a),where=scale>1e-12)
    unit[scale[:,0]<=1e-12]=[1.,0.]
    r=(unit*b).sum(-1,keepdims=True)
    along=unit*r
    equal=unit*np.where(r<0.,-1.,1.)*np.linalg.norm(b,axis=-1,keepdims=True)
    return np.stack([a,along,equal,b])
def plan(m,wrist,dxy):
    v=np.zeros((5,3))
    v[0]=wrist[:3]-m['xyz'][0]
    v[1:,:2]=dxy
    path=m['xyz']+m['alpha']@v
    return path,m['orientation'],m['act']
def step(p,k,now):
    xyz,rots,base=p
    rot=(Rotation.from_quat(rots[k])*Rotation.from_rotvec(now[3:6]).inv()).as_rotvec()
    # Average normalized action plus feedback every simulator step
    a=base[k].copy()
    a[:3]+=.25*(xyz[k]-now[:3])/.05
    a[3:6]+=.25*rot/.5
    return np.clip(a,-1.,1.)
