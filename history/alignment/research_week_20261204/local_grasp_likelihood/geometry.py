"""Local appearance evidence at fixed, physically corresponding candidate points."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax, logsumexp
from scipy.spatial.transform import Rotation

MODALITIES=('memory','dino')
OFFSETS=np.array([(x*.01,y*.01,0.) for y in range(-4,5) for x in range(-4,5)])

def project(points, pose, calibration, camera):
    v=calibration[camera]
    if camera=='external':
        rotation=np.asarray(v['world_rotation'])
        origin=np.asarray(v['world_xyz'])
    else:
        hand=Rotation.from_rotvec(pose[3:6]).as_matrix()
        rotation=hand@v['hand_to_camera_rotation']
        origin=pose[:3]+hand@v['grip_to_camera_in_hand']
    local=(points-origin)@rotation
    depth=-local[:,2]
    uv=.5-.5*local[:,:2]/np.maximum(depth[:,None],1e-10)/np.tan(np.deg2rad(v['fovy']/2))
    return uv,(depth>0)&(uv>=0).all(1)&(uv<1).all(1)

def sample_grid(grid,uv,visible):
    # Pixel centers have coordinates (col+.5)/14 and (row+.5)/14.
    q=np.clip(14*uv-.5,0,13)
    a=q.astype(int); b=np.minimum(a+1,13); fx,fy=(q-a).T
    top=(1-fx[:,None])*grid[a[:,1],a[:,0]]+fx[:,None]*grid[a[:,1],b[:,0]]
    bot=(1-fx[:,None])*grid[b[:,1],a[:,0]]+fx[:,None]*grid[b[:,1],b[:,0]]
    out=(1-fy[:,None])*top+fy[:,None]*bot
    out[~visible]=0
    return out

def descriptors(grids,pose,calibration,points):
    result={m:[] for m in MODALITIES}; visible=[]
    for i,camera in enumerate(('external','wrist')):
        uv,good=project(points,pose,calibration,camera)
        visible.append(int(good.sum()))
        for m in MODALITIES:
            result[m].append(sample_grid(grids[m][i],uv,good))
    return {m:np.column_stack(v) for m,v in result.items()},visible

def target_density(points,targets):
    return softmax(-.5*np.square((points[None,:,:2]-targets[:,None,:2])/.01).sum(2),axis=1)

def fit(design, labels, prior):
    # The softmax is invariant to a sample-specific intercept.
    design=design-design.mean(axis=1,keepdims=True)
    scale=np.maximum(np.sqrt(np.mean(design**2,axis=(0,1))),1e-5)
    x=design/scale
    def loss(w):
        s=x@w+np.log(prior)
        residual=(softmax(s,axis=1)-labels)/len(labels)
        value=(logsumexp(s,axis=1)-(labels*s).sum(1)).mean()+.015*(w@w)
        grad=np.einsum('nc,ncd->d',residual,x)+.03*w
        return value,grad
    res=minimize(loss,np.zeros(x.shape[-1]),jac=True,method='L-BFGS-B',
                 options={'ftol':1e-12,'gtol':1e-8,'maxiter':300})
    assert res.success and np.max(np.abs(res.jac))<2e-5, res.message
    return dict(scale=scale.tolist(),weights=res.x.tolist(),iterations=int(res.nit))

def predict(x,prior,coef):
    x=(x-x.mean(0))/coef['scale']
    return softmax(np.log(prior)+x@coef['weights'])

def fixture():
    yy,xx=np.indices((14,14))
    feat=np.stack((xx,yy),axis=-1)
    uv=np.array([[3.75/14,7.25/14],[1.1,.3],[.5/14,13.5/14]])
    actual=sample_grid(feat,uv,np.array([True,False,True]))
    np.testing.assert_allclose(actual,[[3.25,6.75],[0,0],[0,13]])
    label=target_density(OFFSETS,OFFSETS[[1,70]])
    assert np.array_equal(label.argmax(1),[1,70])
    x=np.zeros((2,81,2))
    for i in range(2):x[i,:,0]=label[i]
    p=label.mean(0)
    coef=fit(x,label,p)
    assert all(predict(x[i],p,coef).argmax()==j for i,j in enumerate([1,70]))
