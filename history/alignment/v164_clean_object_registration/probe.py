"""Check replayed object coordinates against the original clean RGB, per frame."""

from argparse import ArgumentParser
import json
import os
from pathlib import Path
import sys

import cv2
import numpy as np
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation

from v33.common import ROOT, allocation, digest, now, sha, write
from v149_background_contact_replay.replay import Trace
from v150_clean_demo_physics.link_drawer import FILENAME
from v150_clean_demo_physics.prepare_reconstruction import LOCK
from v150_clean_demo_physics.reconstruct import sampled_frames
from v153_clean_stereo_tracks.geometry import forward_backward


BASE = Path(__file__).resolve().parent
CAMERAS = dict(image='agentview', wrist_image='robot0_eye_in_hand')
SHIFTS = ((12,0),(-12,0),(0,12),(0,-12))
STRIDE = 8


def gray(rgb):
    return cv2.cvtColor(np.ascontiguousarray(rgb),cv2.COLOR_RGB2GRAY)


def gradient(image):
    return np.stack([cv2.Sobel(image,cv2.CV_32F,dx,dy,ksize=3) for dx,dy in ((1,0),(0,1))],axis=-1)


def cosine(left,right):
    a,b = left.flatten(),right.flatten()
    denom = np.linalg.norm(a)*np.linalg.norm(b)
    return float(np.dot(a,b)/denom) if denom>1e-6 else 0.


def corroborate(replayed, original, silhouette):
    area = int(silhouette.sum())
    if area < 64:
        return dict(visible_pixels=area,accepted=False,reason='too_small_or_occluded')
    support = cv2.dilate(silhouette.astype(np.uint8),np.ones((3,3),np.uint8)).astype(bool)
    # Keep the predeclared wrong translations inside the native image.
    support[:13] = support[-13:] = False
    support[:,:13] = support[:,-13:] = False
    if support.sum()<64:
        return dict(visible_pixels=area,accepted=False,reason='insufficient_interior_support')
    a,b = gradient(replayed),gradient(original)
    expected = a[support]
    aligned = cosine(expected,b[support])
    shifted = [cosine(expected,np.roll(b,shift,axis=(0,1))[support]) for shift in SHIFTS]
    corners = cv2.goodFeaturesToTrack(replayed,48,.012,4,mask=support.astype(np.uint8))
    matched, error = 0, None
    if corners is not None:
        restored,valid = forward_backward(replayed,original,corners)
        matched = int(valid.sum())
        if matched:
            error = float(np.median(np.linalg.norm(restored[valid,0]-corners[valid,0], axis=-1)))
    passed = aligned>=.60 and aligned-max(shifted)>=.15 and matched>=3 and error is not None and error<=2.
    v,u = np.nonzero(silhouette)
    return dict(visible_pixels=area, accepted=passed, gradient_cosine=aligned, wrong_shifts=shifted,
                median_corner_displacement=error, n_corners=matched, simulated_silhouette_center_px=[float(u.mean()),float(v.mean())])


def checks():
    rng = np.random.default_rng(164)
    a = cv2.GaussianBlur(rng.integers(0,160,size=(256,256),dtype=np.uint8),(5,5),0)
    support = np.zeros(a.shape,dtype=bool)
    support[92:151,105:150]=True
    b = (a.astype(np.float32)*.9+32).astype(np.uint8)
    assert corroborate(a,b,support)['accepted']
    assert not corroborate(a,np.roll(b,12,axis=0),support)['accepted']
    assert not corroborate(a,b,np.zeros_like(support))['accepted']
    return dict(brightness_change_preserves_geometry=True,wrong_shift_rejected=True,occluded_rejected=True)


def locked_input():
    plan = json.loads(LOCK.read_bytes())
    assert plan['identity_sha256'] == digest({k:v for k,v in plan.items() if k!='identity_sha256'})
    assert all(sha(ROOT/path)==h for path,h in plan['source_sha256'].items())
    return plan


def segmentation_geoms(env, trace):
    body = env.sim.model.geom_bodyid
    parent = env.sim.model.body_parentid
    result = {}
    for name,target,movable in zip(trace.names,trace.bodies,trace.movable,strict=True):
        if movable:
            branches = {int(target)}
            for i in range(int(target)+1,len(parent)):
                if int(parent[i]) in branches:
                    branches.add(i)
            geoms = np.flatnonzero(np.isin(body,list(branches)))
            assert len(geoms)>0
            result[name] = geoms
    assert result
    return result


def replay(env,case,plan):
    from mujoco import mjtObj
    from robosuite.utils.transform_utils import quat2axisangle

    parquet, params = (ROOT/case[name] for name in ('original_parquet','source_input'))
    assert sha(parquet)==case['parquet_sha256'] and sha(params)==case['source_input_sha256']
    item = pq.read_table(parquet,columns=['observation.state','action']).to_pandas()
    truth,logged = (np.stack(item[k]) for k in ('observation.state','action'))
    with np.load(params,allow_pickle=False) as file:
        initial, actions = file['clean_raw_initial_state'],file['expert_actions']
    assert np.abs((1-actions[:,6])/2-logged[:,6]).max()<1e-6
    assert np.abs(actions[:,:6]-logged[:,:6]).max()<1e-6
    selected = set(range(0,len(actions),STRIDE))
    refs={view:sampled_frames(ROOT,case['existing_videos'][view],selected,len(actions)) for view in CAMERAS}
    env.reset()
    env.set_init_state(initial)
    for _ in range(plan['settings']['warmup_steps']):
        obs,_,_,_=env.step([0,0,0,0,0,0,-1])
    trace = Trace(env)
    masks = segmentation_geoms(env,trace)
    limits = plan['admission']
    rows = []
    for frame, command in enumerate(actions):
        if frame in selected:
            pose = np.r_[obs['robot0_eef_pos'],quat2axisangle(obs['robot0_eef_quat'].copy()),obs['robot0_gripper_qpos']]
            target = truth[frame]
            position = float(np.linalg.norm(pose[:3]-target[:3]))
            orientation = float((Rotation.from_rotvec(pose[3:6]).inv()*Rotation.from_rotvec(target[3:6])).magnitude())
            aperture = float(np.abs(pose[6:]-target[6:]).max())
            pose_ok = position<=limits['max_position_metres'] and orientation<=limits['max_rotation_radians'] and aperture<=limits['max_gripper_metres']
            subjects={name:{} for name in masks}
            for view,camera in CAMERAS.items():
                seg = env.sim.render(width=256,height=256,camera_name=camera,segmentation=True)[::-1,::-1]
                pix = gray(obs[camera+'_image'][::-1,::-1])
                original = gray(refs[view][frame])
                is_geom = seg[:,:,0]==int(mjtObj.mjOBJ_GEOM)
                for name,geoms in masks.items():
                    silhouette = is_geom & np.isin(seg[:,:,1],geoms)
                    subjects[name][view] = corroborate(pix,original,silhouette)
            coords = {name:env.sim.data.body_xpos[env.env.obj_body_id[name]].tolist() for name in masks}
            rows.append(dict(frame=frame,pose_ok=pose_ok,position_error_m=position,orientation_error_rad=orientation,
                             aperture_error_m=aperture,views=subjects,replay_object_xyz=coords))
        obs,_,done,_=env.step(command.tolist())
    assert len(rows)==len(selected) and env.check_success() and done
    return dict(episode=case['episode'],split=case['split'],rows=rows)


def metric(result):
    rows=result['rows']
    names=list(rows[0]['views'])
    counts={}
    for name in names:
        good = {view:{r['frame'] for r in rows if r['pose_ok'] and r['views'][name][view]['accepted']} for view in CAMERAS}
        both = set.intersection(*good.values())
        xyz = {r['frame']:np.asarray(r['replay_object_xyz'][name]) for r in rows}
        motion = [float(np.linalg.norm(xyz[t+STRIDE]-xyz[t])) for t in both if t+STRIDE in both]
        counts[name] = dict(view_frames={k:len(v) for k,v in good.items()}, joint_frames=len(both),
                            verified_horizon_pairs=len(motion),joint_pairs_move_2cm=sum(x>=.02 for x in motion))
    return dict(sampled=len(rows),pose_matched=sum(r['pose_ok'] for r in rows),objects=counts)


def run():
    import torch

    device = allocation()
    assert 'H100' in torch.cuda.get_device_name().upper()
    plan = locked_input()
    job = os.environ['SLURM_JOB_ID']; out=BASE/f'GPU_{job}'; out.mkdir()
    cv2.setNumThreads(1)
    inputs = (Path(__file__), LOCK, ROOT/'alignment/v150_clean_demo_physics/reconstruct.py',
              ROOT/'alignment/v153_clean_stereo_tracks/geometry.py')
    frozen = dict(utc=now(),job=job,node=device['NodeList'],tests=checks(),stride=STRIDE,
                  baseline_plan=plan['identity_sha256'],sources={str(p):sha(p) for p in inputs},
                  geometry_criteria='gradient cosine >=.60, <=2px median corner displacement, >=.15 ahead of each 12px wrong shift',
                  only_original_clean=True)
    write(out/'plan.json',frozen)
    vendor=ROOT/'phase1/vendor/LIBERO'
    os.environ['LIBERO_CONFIG_PATH']=str(ROOT/'phase1/configs/libero')
    sys.path.insert(0,str(vendor))
    from bind_egl_cuda import bind_egl_to_current_cuda
    from simulator_logging import prepare_simulator_logging

    prepare_simulator_logging(out)
    bind_egl_to_current_cuda(out/'binding')
    from libero.libero.envs import OffScreenRenderEnv

    env = OffScreenRenderEnv(bddl_file_name=str(vendor/'libero/libero/bddl_files/libero_10'/FILENAME.replace('_demo.hdf5','.bddl')),
                             camera_heights=256,camera_widths=256)
    env.seed(plan['settings']['seed'])
    results = []
    try:
        for case in plan['records']:
            result = replay(env,case,plan)
            result['metrics']=metric(result)
            path=out/f"episode_{result['episode']}.json";write(path,result)
            results.append(dict(episode=result['episode'],split=result['split'],metrics=result['metrics'],sha256=sha(path)))
            print(result['episode'], result['metrics'],flush=True)
    finally:
        env.close()
    write(out/'completed.json',dict(utc=now(),job=job,plan_sha256=sha(out/'plan.json'),results=results,only_original_clean=True,
                                     exact_same_source_episode=True,training_updates=0,new_scored_rollouts=0,
                                     raw_replay_not_added_to_training=True))


if __name__ == '__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('--self-test',action='store_true')
    args=cli.parse_args()
    print(checks()) if args.self_test else run()
