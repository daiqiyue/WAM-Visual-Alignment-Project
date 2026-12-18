"""Recover the original clean dataset pixel axes from measured wrist motion."""

from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from v6.data import Windows
from v33.common import digest, now, sha, write
from v94_parallel_predictive_evaluation.result_audit.audit import read
from v142_projected_grasp.camera_geometry import BASE, point_and_rotation
from v142_projected_grasp.rgb_geometry import SIGNS


GEOMETRY=BASE/'completed.json'
OUT=BASE/'dataset_pixel_axes.json'
LOOKAHEAD=4


def skew(v):
    x,y,z=v
    return np.array([[0,-z,y],[z,0,-x],[-y,x,0]])


def fundamental(before,after,fovy,signs,shape):
    h,w=shape
    a,qa=before;b,qb=after
    basis=np.diag([*signs,-1])
    rotation=basis@qb.T@qa@basis
    displacement=basis@qb.T@(a-b)
    assert np.linalg.norm(displacement)>1e-5
    foc=(h/2)/np.tan(np.deg2rad(fovy)/2)
    inverse=np.linalg.inv(np.array([[foc,0,(w-1)/2],[0,foc,(h-1)/2],[0,0,1.]]))
    return inverse.T @ skew(displacement) @ rotation @ inverse


def pixel_error(F,a,b):
    x=np.column_stack((a,np.ones(len(a)))); y=np.column_stack((b,np.ones(len(b))))
    to_second=x@F.T; to_first=y@F
    scored=np.abs((y*to_second).sum(1))
    scales=np.sqrt(np.linalg.norm(to_second[:,:2],axis=1)**2+np.linalg.norm(to_first[:,:2],axis=1)**2)
    assert (scales>1e-15).all()
    return scored/scales


def tests():
    before=(np.zeros(3),np.eye(3));after=(np.array([.02,.03,.01]),np.eye(3)); sign=(-1,-1); shape=(256,256);fovy=80
    focal=128/np.tan(np.deg2rad(fovy)/2)
    pts=np.array([[.1,.2,-.7],[-.2,.1,-.8],[.05,-.1,-.4]])
    def camera(p,t):
        q=p-t
        return q[:,:2]/(-q[:,2:3])*np.asarray(sign)*focal+127.5
    a,b=(camera(pts,v[0]) for v in (before,after))
    good=fundamental(before,after,fovy,sign,shape)
    bad=fundamental(before,after,fovy,(1,-1),shape)
    assert pixel_error(good,a,b).max()<1e-10 and pixel_error(bad,a,b).min()>.1
    return dict(known_pose_and_sign_recovered=True,wrong_horizontal_flip_detected=True)


def correspondences(first,second):
    a,b=(cv2.cvtColor(x,cv2.COLOR_RGB2GRAY) for x in (first,second))
    h,w=a.shape
    mask=np.zeros(a.shape,np.uint8);mask[8:int(h*.72),8:w-8]=255
    points=cv2.goodFeaturesToTrack(a,maxCorners=180,qualityLevel=.012,minDistance=5,mask=mask)
    if points is None:return np.zeros((0,2)),np.zeros((0,2))
    end,f,_=cv2.calcOpticalFlowPyrLK(a,b,points,None,winSize=(19,19),maxLevel=3)
    if end is None:return np.zeros((0,2)),np.zeros((0,2))
    back,g,_=cv2.calcOpticalFlowPyrLK(b,a,end,None,winSize=(19,19),maxLevel=3)
    if back is None:return np.zeros((0,2)),np.zeros((0,2))
    x,y,z=(arr[:,0,:] for arr in (points,end,back))
    keep=(f[:,0]>0)&(g[:,0]>0)&(np.linalg.norm(z-x,axis=1)<.8)&(np.linalg.norm(y-x,axis=1)>.4)
    keep &= np.isfinite(y).all(axis=1)&(y[:,0]>=4)&(y[:,0]<w-4)&(y[:,1]>=4)&(y[:,1]<h*.75)
    return x[keep],y[keep]


def main():
    cv2.setNumThreads(1);geometry=read(GEOMETRY); data=Windows('validation')
    assert not geometry['used_Plus'] and geometry['used_original_clean_proprio_only']
    observations={e['episode_index']:e for e in data.episodes}
    schedule=[]
    for task in range(10):
        seen=set()
        for row in sorted((r for r in geometry['rows']['validation'] if r['task']==task),key=lambda r:digest(['v142_original_rgb_motion',r['episode'],r['anchor']])):
            if row['episode'] in seen:continue
            seen.add(row['episode']);schedule.append(row)
            if len(seen)==4:break
        assert len(seen)==4
    rows=[]
    for q in schedule:
        e=observations[q['episode']];assert e['split']=='validation' and q['anchor']+LOOKAHEAD<q['close']
        table,frames=data.episode(e['episode_index']);times=(q['anchor'],q['anchor']+LOOKAHEAD)
        images=frames['wrist_image'][list(times)]
        state=[np.asarray(table.iloc[t]['observation.state']) for t in times]
        calibration=geometry['camera_calibration'][e['instruction']]['geometry']['wrist']
        a,b=(point_and_rotation(x,calibration,'wrist') for x in state)
        distance=float(np.linalg.norm(a[0]-b[0]));raw=dict(episode=e['episode_index'],anchor=q['anchor'],task=q['task'],position_delta_metres=distance)
        left,right=correspondences(*images)
        if len(left)<12 or distance<.0005:
            rows.append(dict(**raw,status='insufficient_motion_or_tracks',tracks=len(left)))
            continue
        values={','.join(map(str,s)):float(np.median(pixel_error(fundamental(a,b,calibration['fovy'],s,images.shape[1:3]),left,right))) for s in SIGNS}
        rows.append(dict(**raw,status='measured',tracks=len(left),median_pixel_residuals=values))
    accepted=[r['median_pixel_residuals'] for r in rows if r['status']=='measured']
    assert len(accepted)>=20
    median={name:float(np.median([r[name] for r in accepted])) for name in accepted[0]}
    wins=Counter(min(r,key=r.get) for r in accepted)
    ordered=sorted(median,key=median.get);first,second=ordered[:2]
    decisive=wins[first]>=.8*len(accepted) and median[first]<.70*median[second]
    assert not OUT.exists()
    write(OUT,dict(utc=now(),status='complete_clean_dataset_epipolar_audit',only_original_clean_images=True,
        test=tests(),view='wrist',cameras_relative_pose_from_original_proprio=True,measured=len(accepted),planned=len(schedule),
        all_candidates_median_pixel_residuals=median,wins=dict(wins),
        signs=list(map(int,first.split(','))) if decisive else None,
        confirmation_rule='At least 80% winning comparisons and median residual below 70% of next best orientation.',
        rows=rows,source_sha256={str(f):sha(f) for f in (Path(__file__),GEOMETRY)},new_policy_updates=0,new_rollouts=0))
    print('clean wrist orientation',median,dict(wins),len(accepted),first,decisive,flush=True)


if __name__=='__main__':
    tests();main()
