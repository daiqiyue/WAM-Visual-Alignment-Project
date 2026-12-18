"""Check camera pixel axes and wrist self-occlusion without changing a policy."""

from collections import Counter
from pathlib import Path
import os
import sys
import xml.etree.ElementTree as ET

import cv2
import mujoco
import numpy as np

from v6.data import Windows
from v33.common import ROOT, now, sha, write
from v94_parallel_predictive_evaluation.result_audit.audit import read
from v141_clean_carry_targets.pose_probe import LABEL
from v142_projected_grasp.camera_geometry import BASE, LIBERO, project


SIZE=256
WRIST='robot0_eye_in_hand'
CAMERAS=('agentview',WRIST)
SIGNS=((1,1),(1,-1),(-1,1),(-1,-1))
MARKERS=((-.43,-.25),(.21,.41),(.52,-.38))


def pixels(xy, signs):
    return (1+np.asarray(xy)*np.asarray(signs)) * (SIZE/2.) - .5


def camera(sim,name):
    index=sim.model.camera_name2id(name)
    return (sim.data.cam_xpos[index].copy(),sim.data.cam_xmat[index].reshape(3,3).copy(),float(sim.model.cam_fovy[index]))


def marker_axes(env,out):
    from robosuite import macros
    from robosuite.utils.camera_utils import get_real_depth_map

    sim=env.sim
    state=sim.get_state().flatten()
    cameras={name:camera(sim,name) for name in CAMERAS}
    xml=ET.fromstring(sim.model.get_xml());world=xml.find('worldbody');assert world is not None
    near=sim.model.stat.extent*sim.model.vis.map.znear
    marker_depth=max(.055,3*float(near))
    landmarks={}
    for idx,(name,(center,rot,fovy)) in enumerate(cameras.items()):
        for k,(x,y) in enumerate(MARKERS):
            scale=marker_depth*np.tan(np.deg2rad(fovy)/2)
            pos=center+rot@np.asarray([x*scale,y*scale,-marker_depth]); geom=f'v142_marker_{idx}_{k}'
            ET.SubElement(world,'geom',name=geom,type='sphere',size='.0016',pos=' '.join(map(str,pos)),
                          rgba='1 0 1 1',contype='0',conaffinity='0',group='1')
            visible,xy,z=project(pos,center,rot,fovy)
            assert visible and np.allclose(xy,[x,y]) and np.isclose(z,marker_depth)
            landmarks[geom]=(name,pos,xy)
    env.reset_from_xml_string(ET.tostring(xml,encoding='unicode'))
    obs=env.set_init_state(state)
    sim=env.sim
    assert np.array_equal(state,sim.get_state().flatten())
    result=[]
    for name in CAMERAS:
        actual_camera=camera(sim,name)
        for a,b in zip(cameras[name],actual_camera,strict=True):
            np.testing.assert_allclose(a,b,rtol=0,atol=5e-6)
        rgb, depth=sim.render(camera_name=name,width=SIZE,height=SIZE,depth=True)
        raw=sim.render(camera_name=name,width=SIZE,height=SIZE,segmentation=True)
        convention=1 if macros.IMAGE_CONVENTION=='opengl' else -1
        assert np.array_equal(obs[f'{name}_image'],rgb[::convention])
        # The released evaluator reverses both axes of the observed image.
        policy_mask=raw[::convention][::-1,::-1]
        for geom,(view,position,original_xy) in landmarks.items():
            if view!=name:continue
            idx=sim.model.geom_name2id(geom)
            actual_position=sim.data.geom_xpos[idx].copy()
            np.testing.assert_allclose(position,actual_position,rtol=0,atol=5e-6)
            visible,xy,z=project(actual_position,*actual_camera)
            assert visible and np.max(np.abs(np.asarray(xy)-original_xy))<1e-3
            marker=(raw[...,0]==int(mujoco.mjtObj.mjOBJ_GEOM)) & (raw[...,1]==idx)
            policy=(policy_mask[...,0]==int(mujoco.mjtObj.mjOBJ_GEOM)) & (policy_mask[...,1]==idx)
            assert marker.sum()>5 and policy.sum()==marker.sum(), (name,geom,int(marker.sum()))
            raw_yx=np.argwhere(marker).mean(axis=0);policy_yx=np.argwhere(policy).mean(axis=0)
            measured=float(np.median(get_real_depth_map(sim,depth)[marker]))
            assert z-.0025<=measured<=z+.0005,(name,measured,z)
            result.append(dict(camera=name,geom=geom,xy=xy,raw_xy=raw_yx[::-1].tolist(),policy_xy=policy_yx[::-1].tolist(),
                               sphere_center_depth=z,measured_depth=measured))
    def best(keys):
        errors=[(max(float(np.linalg.norm(pixels(r['xy'],s)-np.asarray(r[keys]))) for r in result),s) for s in SIGNS]
        order=sorted(errors)
        assert order[0][0]<2. and order[1][0]>20.,order
        return dict(max_pixel_error=order[0][0],signs=list(order[0][1]),other_max_errors=[v for v,_ in order[1:]])
    report=dict(raw=best('raw_xy'),policy=best('policy_xy'),observation_convention=macros.IMAGE_CONVENTION,rows=result)
    assert report['raw']['signs']==[1,1]
    assert report['policy']['signs']==[-1,-convention]
    write(out/'marker_axes.json',report)
    return report


def hand_model(env):
    sim=env.sim; model=sim.model._model
    names=[mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_BODY,int(i)) or '' for i in model.geom_bodyid]
    shapes=np.array([('gripper' in name or name=='robot0_right_hand') for name in names])
    visible=shapes & (model.geom_group==1)
    assert visible.sum() >= 3, (int(visible.sum()),sorted(set(n for n in names if 'hand' in n or 'gripper' in n)))
    model.geom_group[~visible]=5
    option=sim._render_context_offscreen.vopt
    option.geomgroup[:]=0
    option.geomgroup[1]=1
    ids=[]
    for tail in ('finger_joint1','finger_joint2'):
        found=[i for i in range(model.njnt) if (mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_JOINT,i) or '').endswith(tail)]
        assert len(found)==1,(tail,found)
        ids.append(int(model.jnt_qposadr[found[0]]))
    return ids,visible


def hand_depth(env,joints,positions,gripper):
    from robosuite.utils.camera_utils import get_real_depth_map

    sim=env.sim
    sim.data.qpos[joints]=positions
    sim.forward()
    _,depth=sim.render(camera_name=WRIST,width=SIZE,height=SIZE,depth=True)
    seg=sim.render(camera_name=WRIST,width=SIZE,height=SIZE,segmentation=True)
    index=seg[...,1]
    real=(seg[...,0]==int(mujoco.mjtObj.mjOBJ_GEOM)) & (index>=0) & (index<len(gripper))
    observed=np.zeros(real.shape,dtype=bool);observed[real]=gripper[index[real]]
    assert observed.any() and np.array_equal(observed,real)
    return get_real_depth_map(sim,depth),observed


def obstruction(depth, mask, record):
    if not record['in_geometric_frustum']:
        return None
    u,v=np.clip(np.rint(pixels(record['xy'],(1,1))).astype(int),0,SIZE-1)
    foreground=bool(mask[v,u])
    return dict(robot_pixel=foreground,blocked_by_gripper=bool(foreground and depth[v,u]+.003 < record['depth_metres']),
                surface_depth_metres=float(depth[v,u]) if foreground else None)


def edge_score(rgb,mask):
    image=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    grad=cv2.magnitude(cv2.Sobel(image,cv2.CV_32F,1,0),cv2.Sobel(image,cv2.CV_32F,0,1))
    scores={}
    kernel=np.ones((3,3),np.uint8)
    for sx,sy in SIGNS:
        mapped=mask[::sy,::sx].astype(np.uint8)
        diff=cv2.morphologyEx(mapped,cv2.MORPH_GRADIENT,kernel)>0
        diff[:4]=diff[-4:]=False;diff[:,:4]=diff[:,-4:]=False
        assert diff.any()
        scores[f'{sx},{sy}']=float(grad[diff].mean())
    return scores


def coverage(env,geom,original):
    joints,visible=hand_model(env)
    sources={split:{(r['episode'],r['anchor']):r for r in original['per_event'][split]} for split in ('train','validation')}
    all_rows=[]
    validation=Windows('validation')
    order=sorted(geom['rows']['validation'],key=lambda r:(r['anchor'],r['episode']))
    selected=set()
    for task in range(10):
        picked={}
        for r in order:
            if r['task']==task and r['episode'] not in picked and len(picked)<2:
                picked[r['episode']]=r['anchor']
        assert len(picked)==2
        selected.update(picked.items())
    for split in ('train','validation'):
        for row in geom['rows'][split]:
            key=(row['episode'],row['anchor'])
            event=sources[split][key]
            depth,mask=hand_depth(env,joints,event['observed_state_and_pose_change'][6:8],visible)
            locations=row['projections']['wrist']
            scores={name:obstruction(depth,mask,locations[name]) for name in ('close_grip','carried_grip_16')}
            image_audit=None
            if split=='validation' and key in selected:
                sample=validation.at(dict(episode_index=row['episode'],task_index=row['task'],frame=row['anchor'],split=split))
                image_audit=edge_score(sample['current'].wrist_image,mask)
            all_rows.append(dict(episode=row['episode'],task=row['task'],anchor=row['anchor'],split=split,scores=scores,
                                 training_format_original_clean_RGB_edge_scores=image_audit))
    assert sum(r['training_format_original_clean_RGB_edge_scores'] is not None for r in all_rows)==20
    return all_rows


def main():
    from bind_egl_cuda import bind_egl_to_current_cuda

    job=os.environ['SLURM_JOB_ID']; out=BASE/f'RGB_{job}';out.mkdir()
    binding=bind_egl_to_current_cuda(out/'binding')
    sys.path.insert(0,str(LIBERO));os.environ['LIBERO_CONFIG_PATH']=str(ROOT/'phase1/configs/libero')
    from libero.libero import benchmark,get_libero_path
    from libero.libero.envs.env_wrapper import OffScreenRenderEnv

    geom_file=BASE/'completed.json'; geometry=read(geom_file)
    assert not geometry['used_Plus'] and geometry['used_original_clean_proprio_only']
    assert all(sha(p)==v for p,v in geometry['source_sha256'].items())
    lab=read(LABEL); assert not lab['Plus_data_read']
    task=benchmark.get_benchmark_dict()['libero_10']().get_task(0)
    bddl=Path(get_libero_path('bddl_files'))/task.problem_folder/task.bddl_file
    options=dict(bddl_file_name=str(bddl),camera_heights=SIZE,camera_widths=SIZE)
    env=OffScreenRenderEnv(**options)
    try:
        env.seed(142);env.reset(); marker=marker_axes(env,out)
    finally:
        env.close()
    env=OffScreenRenderEnv(**options,use_camera_obs=False)
    try:
        env.seed(142);env.reset();rows=coverage(env,geometry,lab)
    finally:
        env.close()
    summary={}
    for split in ('train','validation'):
        found=[row for row in rows if row['split']==split]
        assert len(found)==len(geometry['rows'][split])
        summary[split]={name:dict(in_frustum=sum(row['scores'][name] is not None for row in found),
                blocked=sum(bool(row['scores'][name] and row['scores'][name]['blocked_by_gripper']) for row in found))
                for name in ('close_grip','carried_grip_16')}
    compare=[r['training_format_original_clean_RGB_edge_scores'] for r in rows if r['training_format_original_clean_RGB_edge_scores'] is not None]
    wins=Counter(max(a,key=a.get) for a in compare)
    average={m:float(np.mean([a[m] for a in compare])) for m in compare[0]}
    write(out/'completed.json',dict(utc=now(),job=job,status='complete_clean_rgb_pixel_and_gripper_only_visibility',binding=binding,
        marker_axes_sha256=sha(out/'marker_axes.json'),raw_and_policy_axis_signs={k:marker[k]['signs'] for k in ('raw','policy')},
        original_clean_RGB_edge_check=dict(n=len(compare),wins=dict(wins),average_gradient=average,scope='Gripper silhouette agreement with original clean RGB is a proxy. No object depths are available.'),
        self_occlusion=summary,rows=rows,sources={str(p):sha(p) for p in (Path(__file__),geom_file,LABEL,bddl)},
        simulated_policy_actions=0,training_frames_generated=0,used_Plus=False,rollouts=0,model_updates=0))
    print(summary,wins,average,flush=True)


if __name__=='__main__':
    main()
