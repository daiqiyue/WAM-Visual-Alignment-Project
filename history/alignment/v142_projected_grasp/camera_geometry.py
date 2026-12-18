"""Verify clean camera extrinsics and measure visibility of expert pre-grasp targets."""

from collections import defaultdict
import os
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

from v6.data import Windows
from v33.common import ROOT, now, sha, write
from v128_clean_motion_prior.retrieval import read_episode
from v141_clean_carry_targets.pose_probe import LABEL
from v94_parallel_predictive_evaluation.result_audit.audit import read


BASE=Path(__file__).resolve().parent
LIBERO=ROOT/'phase1/vendor/LIBERO'
VIEWS=('external','wrist')


def project(target, camera_xyz, camera_rotation, fovy):
    x,y,z=camera_rotation.T @ (target-camera_xyz)
    depth=-z
    if depth<=0:
        return False, None, float(depth)
    extent=depth*np.tan(np.deg2rad(fovy)/2.)
    xy=[float(x/extent),float(y/extent)]
    return max(abs(v) for v in xy)<=1, xy, float(depth)


def extract(env,obs):
    sim=env.sim
    hand=sim.model.body_name2id('robot0_right_hand')
    hand_xmat=sim.data.body_xmat[hand].reshape(3,3).copy()
    grip=np.asarray(obs['robot0_eef_pos'])
    q=np.asarray(obs['robot0_eef_quat'])
    assert np.allclose(Rotation.from_quat(q).as_matrix(),hand_xmat,rtol=1e-5,atol=1e-5)
    site=sim.model.site_name2id('gripper0_grip_site')
    assert np.allclose(sim.data.site_xpos[site],grip,rtol=1e-6,atol=1e-6)
    record={}
    for name,cam in zip(VIEWS,('agentview','robot0_eye_in_hand'),strict=True):
        idx=sim.model.camera_name2id(cam)
        center=sim.data.cam_xpos[idx].copy(); rotation=sim.data.cam_xmat[idx].reshape(3,3).copy()
        np.testing.assert_allclose(rotation.T@rotation,np.eye(3),atol=1e-10)
        record[name]=dict(world_xyz=center.tolist(),world_rotation=rotation.tolist(),fovy=float(sim.model.cam_fovy[idx]))
        if name=='wrist':
            record[name]['hand_to_camera_rotation']=(hand_xmat.T@rotation).tolist()
            record[name]['grip_to_camera_in_hand']=(hand_xmat.T@(center-grip)).tolist()
    return record


def calibrate():
    sys.path.insert(0,str(LIBERO))
    os.environ['LIBERO_CONFIG_PATH']=str(ROOT/'phase1/configs/libero')
    from libero.libero import benchmark,get_libero_path
    from libero.libero.envs.env_wrapper import ControlEnv

    suite=benchmark.get_benchmark_dict()['libero_10']()
    by_name={}
    for i in range(suite.n_tasks):
        task=suite.get_task(i)
        bddl=Path(get_libero_path('bddl_files'))/task.problem_folder/task.bddl_file
        env=ControlEnv(str(bddl),has_renderer=False,has_offscreen_renderer=False,use_camera_obs=False)
        try:
            env.seed(142);obs=env.reset()
            assert all('image' not in name for name in obs)
            by_name[task.language]=dict(geometry=extract(env,obs),bddl_path=str(bddl),bddl_sha256=sha(bddl))
        finally:
            env.close()
    assert len(by_name)==10
    first=next(iter(by_name.values()))['geometry']['wrist']
    for item in by_name.values():
        wrist=item['geometry']['wrist']
        for name in ('hand_to_camera_rotation','grip_to_camera_in_hand','fovy'):
            np.testing.assert_allclose(wrist[name],first[name],rtol=1e-8,atol=1e-8)
    return by_name


def point_and_rotation(current, view, kind):
    if kind=='external':return np.asarray(view['world_xyz']),np.asarray(view['world_rotation'])
    hand=Rotation.from_rotvec(current[3:6]).as_matrix()
    return current[:3]+hand@np.asarray(view['grip_to_camera_in_hand']),hand@np.asarray(view['hand_to_camera_rotation'])


def targets(split, events, cameras):
    ds=Windows(split); grouped=defaultdict(list)
    for row in events:
        assert row['split']==split
        grouped[row['episode']].append(row)
    results=[]
    for episode in ds.episodes:
        index=episode['episode_index']
        if index not in grouped:continue
        seq,_=read_episode(ds,episode)
        geometry=cameras[episode['instruction']]['geometry']
        for r in grouped[index]:
            current=seq[r['anchor']]
            np.testing.assert_allclose(current,r['observed_state_and_pose_change'][:8],rtol=1e-6,atol=1e-7)
            frame={'current_grip':r['anchor'],'close_grip':r['close_step'],'carried_grip_16':r['close_step']+16}
            assert all(0<=v<len(seq) for v in frame.values())
            points={}
            for kind in VIEWS:
                data=geometry[kind];xyz,rotation=point_and_rotation(current,data,kind)
                points[kind]={}
                for tag, location in frame.items():
                    visible, xy, depth=project(seq[location,:3],xyz,rotation,data['fovy'])
                    points[kind][tag]=dict(in_geometric_frustum=visible,xy=xy,depth_metres=depth)
            results.append(dict(episode=index,task=r['task'],anchor=r['anchor'],close=r['close_step'],split=split,
                                carry_proxy=r['large_lift_and_retained_aperture'],projections=points))
    assert len(results)==len(events)
    return results


def summarize(rows):
    result={}
    for view in VIEWS:
        result[view]={}
        for stage in ('close_grip','carried_grip_16'):
            count=sum(r['projections'][view][stage]['in_geometric_frustum'] for r in rows)
            distance=[]
            for r in rows:
                p=r['projections'][view]
                if p[stage]['xy'] is not None and p['current_grip']['xy'] is not None:
                    distance.append(float(np.linalg.norm(np.subtract(p[stage]['xy'],p['current_grip']['xy']))))
            result[view][stage]=dict(within_frustum=count,cases=len(rows),num_finite_displacements=len(distance),
                median_current_to_target_tokens_on_14grid=float(np.median(distance)*7) if distance else None,
                shifted_more_than_one_patch=sum(d*7>1 for d in distance))
    return result


def tests():
    xyz=np.zeros(3);R=np.eye(3)
    assert project(np.array([0.,0.,-1.]),xyz,R,90)==(True,[0.,0.],1.)
    assert project(np.array([1.,1.,1.]),xyz,R,90)==(False,None,-1.)
    assert project(np.array([1.5,0.,-1.]),xyz,R,90)[0] is False
    assert project(np.array([0.2,0.4,-1.]),xyz,R,90)[1]==[0.2,0.4]
    return dict(front_and_back_correct=True,off_frame_rejected=True,center_and_offset_correct=True)


def main():
    assert os.environ.get('MUJOCO_GL')=='disable' and not os.environ.get('CUDA_VISIBLE_DEVICES')
    assert not (BASE/'completed.json').exists()
    original=read(LABEL);assert original['clean_only'] and not original['Plus_data_read']
    calibration=calibrate()
    results={name:targets(name,original['per_event'][name],calibration) for name in ('train','validation')}
    assert not {r['episode'] for r in results['train']}&{r['episode'] for r in results['validation']}
    aggregate={name:summarize(rows) for name,rows in results.items()}
    write(BASE/'completed.json',dict(utc=now(),job=os.environ['SLURM_JOB_ID'],status='clean_grasp_projection_geometry_screen_complete',
          no_renderer_and_no_environment_actions=True,tests=tests(),camera_calibration=calibration,metrics=aggregate,rows=results,
          used_Plus=False,used_original_clean_proprio_only=True,rollouts=0,model_updates=0,
          image_convention='Normalized raw OpenGL axes x-right y-up. Actual displayed RGB pixel orientation is pending a landmark check; no alignment head uses these coordinates yet.',
          source_sha256={str(p):sha(p) for p in (Path(__file__),LABEL,LIBERO/'libero/libero/envs/env_wrapper.py')}))
    print(aggregate,flush=True)


if __name__=='__main__':
    tests();main()
