"""Validate CPU hand visibility against actual rendered depth, then extend clean labels."""

from collections import Counter, defaultdict
import os
from pathlib import Path
import sys

import mujoco
import numpy as np

from v6.data import Windows
from v33.common import ROOT, now, sha, write
from v94_parallel_predictive_evaluation.result_audit.audit import read
from v128_clean_motion_prior.retrieval import read_episode
from v142_projected_grasp.camera_geometry import BASE, LIBERO
from v142_projected_grasp.grasp_window_coverage import COVERAGE


MARGIN=.003
GRIPPER_GROUP=np.array([0,1,0,0,0,0],np.uint8)


def block(model,data,center,rotation,fovy,raw_xy,depth):
    direction=np.r_[np.asarray(raw_xy)*np.tan(np.deg2rad(fovy)/2),-1.]
    magnitude=np.linalg.norm(direction)
    vector=rotation@direction/magnitude
    geom=np.array([-1],np.int32)
    hit=mujoco.mj_ray(model,data,center,vector,GRIPPER_GROUP,1,-1,geom)
    if hit<0:return None,False
    axial=float(hit/magnitude)
    assert geom[0]>=0 and model.geom_group[geom[0]]==1
    return axial,bool(axial+MARGIN<depth)


def test():
    model=mujoco.MjModel.from_xml_string('<mujoco><worldbody><geom type="sphere" size=".01" pos="0 0 -.10" group="1"/></worldbody></mujoco>')
    data=mujoco.MjData(model);mujoco.mj_forward(model,data)
    anchor=np.zeros(3);R=np.eye(3)
    measured,occluded=block(model,data,anchor,R,75,[0.,0.],.20)
    assert occluded and abs(measured-.09)<1e-7
    assert block(model,data,anchor,R,75,[.6,0.],.20)==(None,False)
    return dict(center_depth_correct=True,empty_ray_clear=True)


def model_fixture():
    sys.path.insert(0,str(LIBERO));os.environ['LIBERO_CONFIG_PATH']=str(ROOT/'phase1/configs/libero')
    from libero.libero import benchmark,get_libero_path
    from libero.libero.envs.env_wrapper import ControlEnv
    t=benchmark.get_benchmark_dict()['libero_10']().get_task(0)
    path=Path(get_libero_path('bddl_files'))/t.problem_folder/t.bddl_file
    env=ControlEnv(str(path),has_renderer=False,has_offscreen_renderer=False,use_camera_obs=False)
    env.seed(142);env.reset()
    return env,path


def set_hand(sim):
    model=sim.model._model
    groups=[]
    for body in model.geom_bodyid:
        name=mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_BODY,int(body)) or ''
        groups.append('gripper' in name or name=='robot0_right_hand')
    visible=np.asarray(groups)&(model.geom_group==1)
    assert visible.sum()>=3
    model.geom_group[~visible]=5
    indices=[]
    for suffix in ('finger_joint1','finger_joint2'):
        found=[i for i in range(model.njnt) if (mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_JOINT,i) or '').endswith(suffix)]
        assert len(found)==1
        indices.append(int(model.jnt_qposadr[found[0]]))
    return indices


def evaluate(records,split,sim,indices):
    ds=Windows(split); ordered=defaultdict(list)
    for r in records:
        assert r['split']==split
        ordered[r['episode']].append(r)
    result=[]
    camera=sim.model.camera_name2id('robot0_eye_in_hand')
    for ep in ds.episodes:
        e=ep['episode_index']
        if e not in ordered:continue
        states,_=read_episode(ds,ep)
        for r in ordered[e]:
            real=None; hit=False
            if r['within_frustum']:
                sim.data.qpos[indices]=states[r['frame'],6:8]
                sim.forward()
                center=sim.data.cam_xpos[camera].copy();rotation=sim.data.cam_xmat[camera].reshape(3,3).copy()
                fovy=float(sim.model.cam_fovy[camera])
                # The prior clean pixel calibration established both axis inversions.
                real,hit=block(sim.model._model,sim.data._data,center,rotation,fovy,-np.asarray(r['label_xy']),r['depth'])
            result.append(dict(**r,hand_blocks=hit,hand_depth_metres=real))
    assert len(result)==len(records)
    return result


def main():
    assert os.environ.get('MUJOCO_GL')=='disable' and not os.environ.get('CUDA_VISIBLE_DEVICES')
    cover=read(COVERAGE); rgb_path=BASE/'RGB_7196271/completed.json';rgb=read(rgb_path)
    assert cover['only_original_clean'] and not rgb['used_Plus'] and rgb['raw_and_policy_axis_signs']['policy']==[-1,-1]
    model,path=model_fixture()
    try:
        indices=set_hand(model.sim)
        train=evaluate(cover['sparse_train_targets'],'train',model.sim,indices)
        hold=evaluate(cover['held_labels_unchanged_at8'],'validation',model.sim,indices)
    finally:
        model.close()
    source={(r['split'],r['episode'],r['anchor']):r['scores']['close_grip'] for r in rgb['rows']}
    replay=defaultdict(list)
    for r in train+hold:
        if r['delay']==8 and r['within_frustum']:
            actual=source[r['split'],r['episode'],r['frame']]
            assert actual is not None
            replay[r['split']].append((actual['blocked_by_gripper'],r['hand_blocks']))
    agreement={s:dict(cases=len(v),matching=sum(a==b for a,b in v),gpu_blocked=sum(a for a,b in v),ray_blocked=sum(b for a,b in v)) for s,v in replay.items()}
    assert agreement['train']['cases']==538 and agreement['validation']['cases']==124
    scopes={key:[r for r in rows if r['within_frustum'] and not r['hand_blocks']] for key,rows in (('train',train),('validation',hold))}
    coverage={k:dict(geometric_clear=len(v),episodes=len({r['episode'] for r in v}),by_delay=dict(sorted(Counter(r['delay'] for r in v).items()))) for k,v in scopes.items()}
    out=BASE/'hand_visibility_coverage.json'; assert not out.exists()
    write(out,dict(utc=now(),job=os.environ['SLURM_JOB_ID'],status='complete_clean_hand_geometry_ray_audit',tests=test(),
          only_original_clean_proprio=True,no_renderer_no_policy_actions=True,comparison_against_rendered_gripper=agreement,coverage=coverage,
          evidence_limit='Only known robot hand geometry. Scene or object occlusion remains unknown. Exact rays and rounded raster pixels may disagree at edges.',
          geometric_positive_rows=scopes,new_policy_updates=0,new_rollouts=0,
          sources={str(p):sha(p) for p in (COVERAGE,rgb_path,path,Path(__file__))}))
    print(agreement,coverage,flush=True)


if __name__=='__main__':
    test();main()
