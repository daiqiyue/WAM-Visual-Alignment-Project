"""Screen metric cross-camera correspondence from real clean video and logged proprioception."""

from collections import Counter
import json
import os
from pathlib import Path

import cv2
import numpy as np

from v6.data import Windows
from v33.common import ROOT, digest, now, sha, write
from v142_projected_grasp.camera_geometry import BASE as CAMERA_BASE, point_and_rotation


BASE=Path(__file__).resolve().parent
GEOMETRY=CAMERA_BASE/'completed.json'
AXES=CAMERA_BASE/'dataset_pixel_axes.json'
OUT=BASE/'screen.json'
TICKS=(-8,-4,0)
SENSOR_CENTRE=127.5
PATCH_PIXELS=256/14


def focal(fovy):
    return 128/np.tan(np.deg2rad(fovy)/2)


def rays(xy, transform, fovy):
    _,rotation=transform
    vectors=np.c_[(SENSOR_CENTRE-xy)/focal(fovy),-np.ones(len(xy))] @ rotation.T
    return vectors/np.linalg.norm(vectors,axis=-1,keepdims=True)


def pixels(xyz, transform, fovy):
    origin,rotation=transform
    view=(xyz-origin)@rotation
    depth=-view[:,2]
    return SENSOR_CENTRE-focal(fovy)*view[:,:2]/np.maximum(depth[:,None],1e-8),depth


def triangulate(a,b,cam_a,cam_b,fovy):
    a_ray,b_ray=rays(a,cam_a,fovy),rays(b,cam_b,fovy)
    A=np.stack([a_ray,-b_ray],axis=-1)
    terms=(np.linalg.pinv(A)@(cam_b[0]-cam_a[0])[None,:,None])[...,0]
    xyz=(cam_a[0]+a_ray*terms[:,:1]+cam_b[0]+b_ray*terms[:,1:])/2
    return xyz, np.linalg.norm(np.cross(a_ray,b_ray),axis=-1), (terms>0).all(axis=-1)


def tests():
    a=(np.zeros(3),np.eye(3)); b=(np.array([.04,0,0]),np.eye(3))
    mid=((a[0]+b[0])/2,np.eye(3))
    xyz=np.array([[-.05,-.12,-.5],[.14,.07,-.6]])
    first,last=[pixels(xyz,c,80)[0] for c in (a,b)]
    saved, parallax,front=triangulate(first,last,a,b,80)
    assert np.allclose(saved,xyz,atol=1e-9) and np.all(parallax>.03) and front.all()
    assert np.allclose(pixels(saved,mid,80)[0],pixels(xyz,mid,80)[0])
    bad=pixels(saved,mid,80)[0]+np.array([64,0])
    assert np.min(np.linalg.norm(bad-pixels(xyz,mid,80)[0],axis=-1))>60
    return dict(metric_projection_2_view_reconstructs_points=True, mismatched_middle_view_rejected=True)


def forward_backward(gray_a,gray_b,coordinates):
    if len(coordinates)==0:
        return coordinates,np.zeros(0,dtype=bool)
    opts=dict(winSize=(19,19),maxLevel=3)
    nxt,ok,_=cv2.calcOpticalFlowPyrLK(gray_a,gray_b,coordinates,None,**opts)
    if nxt is None:
        return coordinates,np.zeros(len(coordinates),dtype=bool)
    back,rev,_=cv2.calcOpticalFlowPyrLK(gray_b,gray_a,nxt,None,**opts)
    if back is None:
        return coordinates,np.zeros(len(coordinates),dtype=bool)
    valid=(ok[:,0]>0)&(rev[:,0]>0)&(np.linalg.norm(back[:,0]-coordinates[:,0],axis=-1)<=.75)
    valid &= ((nxt[:,0]>=3)&(nxt[:,0]<=252)).all(axis=-1)
    return nxt,valid


def wrist_tracks(rgbs):
    sequence=[cv2.cvtColor(im,cv2.COLOR_RGB2GRAY) for im in rgbs]
    corners=cv2.goodFeaturesToTrack(sequence[0],maxCorners=160,qualityLevel=.015,minDistance=6)
    if corners is None:
        return [np.zeros((0,2))]*3
    middle,ok=forward_backward(sequence[0],sequence[1],corners)
    end,ok2=forward_backward(sequence[1],sequence[2],middle[ok])
    return [x[ok2,0] for x in (corners[ok],middle[ok],end)]


def check_case(data, row, camera):
    table, frame=data.episode(row['episode'])
    when=[row['anchor']+t for t in TICKS]
    assert 0<=min(when)<=max(when)==row['anchor']<len(table) and row['split']==data.split
    states=[np.asarray(table.iloc[i]['observation.state']) for i in when]
    wrist=[point_and_rotation(x,camera['wrist'],'wrist') for x in states]
    external=point_and_rotation(states[-1],camera['external'],'external')
    a,m,b=wrist_tracks(frame['wrist_image'][when])
    fovy=camera['wrist']['fovy']
    xyz,parallax,front=triangulate(a,b,wrist[0],wrist[2],fovy)
    predictions=[pixels(xyz,pose,fovy) for pose in wrist]
    errors=np.stack([np.linalg.norm(x[0]-pts,axis=-1) for x,pts in zip(predictions,(a,m,b),strict=True)],axis=-1)
    depths=np.stack([x[1] for x in predictions],axis=-1)
    ext, ext_depth=pixels(xyz,external,camera['external']['fovy'])
    eligible=front & (parallax>=.02)&((depths>.04)&(depths<1.5)).all(axis=-1)&(errors[:,[0,2]].max(axis=-1)<=1.5)
    accepted=eligible&(errors[:,1]<=1.5)
    external_frustum=(ext_depth>.04)&(ext_depth<2.)&((ext>=3)&(ext<=252)).all(axis=-1)
    both=accepted&external_frustum
    local=np.zeros_like(accepted)
    projected=row['projections']['wrist']['close_grip']['xy']
    if projected is not None:
        target=SENSOR_CENTRE-128*np.asarray(projected)
        local=np.linalg.norm(b-target,axis=-1)<=2*PATCH_PIXELS
    # Permute the withheld middle measurements without refitting the 3D points.
    wrong=np.linalg.norm(predictions[1][0]-np.roll(m,1,axis=0),axis=-1)
    control_count=int(np.sum(eligible&external_frustum&(wrong<=1.5))) if len(m)>1 else 0
    points=[dict(wrist_xy=p.tolist(),external_xy=q.tolist(),world_xyz=w.tolist(),mid_reprojection_error=float(e),
                 near_projected_close=bool(l)) for p,q,w,e,l in zip(b[both],ext[both],xyz[both],errors[both,1],local[both],strict=True)]
    return dict(split=data.split,episode=row['episode'],task=row['task'],anchor=row['anchor'],frames=when,
                initial_optical_tracks=len(a),validated_three_wrist_frames=int(accepted.sum()),
                projected_within_both_images=len(points),close_region=int((local&both).sum()),
                permuted_midpoint_control=control_count,points=points,external_visibility_unknown=True)


def run():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES') and not OUT.exists()
    cv2.setNumThreads(1)
    test=tests()
    axes,geometry=(json.loads(p.read_text()) for p in (AXES,GEOMETRY))
    assert axes['signs']==[-1,-1] and axes['only_original_clean_images'] and not geometry['used_Plus']
    schedule={}
    for split in ('train','validation'):
        possible=[r for r in geometry['rows'][split] if r['anchor']>=8]
        selected={}
        for r in sorted(possible,key=lambda v:digest(['v153_stereo',v['episode'],v['anchor']])):
            selected.setdefault(r['episode'],r)
        # All eligible episodes are kept. The complete episode list is fixed without image access.
        schedule[split]=sorted(selected.values(),key=lambda r:r['episode'])
    assert not {r['episode'] for r in schedule['train']} & {r['episode'] for r in schedule['validation']}
    plan=BASE/'plan.json'
    assert not plan.exists()
    write(plan,dict(utc=now(),inputs_only='original clean wrist/proprio and calibration',offsets=TICKS,
                   source_sha256={str(p):sha(p) for p in (GEOMETRY,AXES,Path(__file__),ROOT/'dataset_split_v3.json')},
                   schedules={k:[{n:r[n] for n in ('episode','task','anchor')} for r in v] for k,v in schedule.items()},tests=test))
    result={}
    for name,items in schedule.items():
        data=Windows(name)
        episodes={r['episode_index']:r for r in data.episodes}
        measured=[]
        for r in items:
            camera=geometry['camera_calibration'][episodes[r['episode']]['instruction']]['geometry']
            measured.append(check_case(data,r,camera))
        result[name]=measured
    counts={}
    for split,rows in result.items():
        counts[split]=dict(episodes=len(rows),tasks=len({r['task'] for r in rows}),
            where_validated=Counter(r['task'] for r in rows if r['points']),
            rows_having_projection=sum(bool(r['points']) for r in rows),
            all_projected_points=sum(len(r['points']) for r in rows),
            windows_near_grasp=sum(r['close_region']>0 for r in rows), points_near_grasp=sum(r['close_region'] for r in rows))
    write(OUT,dict(utc=now(),job=os.environ.get('SLURM_JOB_ID'),source_plan_sha256=sha(plan),
          new_train_updates=0,Plus_images=0,counts=counts,results=result,
          interpretation='Verified multi-time wrist geometry only. External projection coverage is not external visibility or object identity.'))
    print(counts,flush=True)


if __name__=='__main__':
    run()
