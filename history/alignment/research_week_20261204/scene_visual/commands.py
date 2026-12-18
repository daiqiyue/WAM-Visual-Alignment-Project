import numpy as np
from scipy.spatial.transform import Rotation

def commands(source,shifts,now,k):
    ref=source['pose'][k]
    rot=(Rotation.from_rotvec(ref[3:6])*Rotation.from_rotvec(now[3:6]).inv()).as_rotvec()
    correction=np.clip(.25*np.r_[(ref[:3]+shifts[k]-now[:3])/.05,rot/.5],-.4,.4)
    raw=source['cmd'][k:k+8].copy()
    raw[:,:6]=np.clip(raw[:,:6]+correction,-1,1)
    assert np.isin(raw[:,6],[-1,1]).all()
    raw[:,6]=raw[:,6]<0
    return raw

