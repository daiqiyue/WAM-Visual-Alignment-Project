"""Ten-task native render/proprio pairing at fixed held-out-from-selection poses.

Both images are rendered anew; no policy, teacher or action is executed.
"""
import argparse
import datetime
import gc
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET
from .cache import BASE, ROOT, sha, digest

PLAN=BASE/'evidence/native10_retry2_plan.json'


def prepare():
    assert not PLAN.exists()
    path=BASE/'evidence/summary.json';summary=json.loads(path.read_text())
    assert summary['status']=='completed_all10_data_qualification'
    layout_path=BASE/'evidence/layout_CPU_retry_result.json';layout=json.loads(layout_path.read_text())
    assert layout['status']=='completed_CPU_support_surface_layout' and layout['XML_episodes_checked']==379 and layout['models_compiled']==10
    failed_path=BASE/'evidence/native10_result.json';failed=json.loads(failed_path.read_text())
    assert failed['status']=='failed_native10_probe' and [r['task_id'] for r in failed['tasks']]==[0,1,2,3]
    assert failed['RGB_images']==48
    storage_path=ROOT/'alignment/v6/storage.json';storage=json.loads(storage_path.read_text())
    selections=[]
    for task_id in range(10):
        row=min((r for r in summary['rows'] if r['task_id']==task_id and r['split']=='train'),key=lambda r:r['episode_index'])
        selections.append(dict(row,frames=sorted({int((row['converted_frames']-1)*q) for q in [.25,.5,.75]})))
    sources=[Path(__file__),layout_path,BASE/'layout_cpu_retry.py',BASE/'native_retry.py',BASE/'evidence/native10_retry_result.json',failed_path,BASE/'native_probe.py',BASE/'evidence/native10_plan.json',BASE/'cache.py',BASE/'native_retry2.sbatch',path,storage_path,
             ROOT/'alignment/scripts/bind_egl_cuda.py',ROOT/'alignment/v8/continue_budgeted.py',
             ROOT/'phase1/envs/models/lib/python3.10/site-packages/robosuite/utils/binding_utils.py']
    for row in selections:sources.extend([Path(row['arrays_path']),Path(row['XML_path'])])
    for row in failed['tasks']:sources.extend([Path(row['asset_dir'])/'native_images.npz',Path(row['asset_dir'])/'rebased_model.xml'])
    plan=dict(status='planned_native10_data_diagnostic',created_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),
              selection='First original training episode by episode index for each task; quarter/middle/three-quarter converted action positions. No model outcome selection.',
              support_surface_rules=layout['rules'],reused_completed_tasks=failed['tasks'],reused_failed_job='6887675',selections=selections,cameras=['agentview','robot0_eye_in_hand'],texture_seed=20261108,
              texture='Same fixed procedural 16-pixel two-color checker as the first-task probe; no LIBERO-Plus asset access.',
              asset_dir=str(Path(storage['assets_root'])/'data_provenance/background_native10_probe_20261108/retry_attempt2'),
              maximum_GPU_job_walltime_seconds=1800,GPU_hour_budget_user_limit=None,
              new_training_updates=0,new_rollouts=0,original_LeRobot_RGB_or_proprio_join_claimed=False,
              sources={str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p):sha(p) for p in sources})
    plan['identity_sha256']=digest(plan);PLAN.write_text(json.dumps(plan,indent=2)+'\n')
    print(json.dumps(dict(status=plan['status'],tasks=10,RGB_images=120,identity_sha256=plan['identity_sha256'])))


def gate():
    plan=json.loads(PLAN.read_text())
    assert digest({k:v for k,v in plan.items() if k!='identity_sha256'})==plan['identity_sha256']
    for name,expected in plan['sources'].items():assert sha(ROOT/name)==expected,name
    assert 'torch' not in sys.modules and 'mujoco' not in sys.modules
    from v8.continue_budgeted import check_allocation
    check_allocation({'GPU_caps_seconds':{'training':1800}},'full')
    fields=dict(s.split('=',1) for s in subprocess.check_output(['scontrol','show','job','-o',os.environ['SLURM_JOB_ID']],text=True,timeout=15).split() if '=' in s)
    assert fields['Account']=='ece' and fields['Partition']=='coe-gpu' and fields['QOS']=='coe-ice' and fields.get('Restarts','0')=='0'
    return plan


def rebase(text,robot_assets,libero_assets):
    xml=ET.fromstring(text)
    for element in xml.iter():
        value=element.get('file')
        if not value:continue
        parts=Path(value).parts
        if 'robosuite' in parts:
            i=max(i for i,x in enumerate(parts) if x=='robosuite');candidate=robot_assets.joinpath(*parts[i+1:])
        else:
            assert 'assets' in parts
            i=max(i for i,x in enumerate(parts) if x=='assets');candidate=libero_assets.joinpath(*parts[i+1:])
        assert candidate.is_file(),Path(value).name
        element.set('file',str(candidate))
    return ET.tostring(xml,encoding='unicode')


def run():
    plan=gate();target=BASE/'evidence/native10_retry2_result.json';assert not target.exists()
    import numpy as np
    from PIL import Image
    output=Path(plan['asset_dir']);output.mkdir(parents=True,exist_ok=False)
    result=dict(status='running',job_id=os.environ['SLURM_JOB_ID'],plan_sha256=plan['identity_sha256'],asset_dir=str(output),
                new_training_updates=0,new_rollouts=0,physics_time_stepped=False,admitted_to_training=False,
                original_LeRobot_RGB_or_proprio_join_verified=False,tasks=[],RGB_images=0)
    result['tasks']=list(plan['reused_completed_tasks']);result['RGB_images']=48
    result['reused_previous_task_count']=4;result['new_task_count']=6
    for reused in plan['reused_completed_tasks']:
        link=output/f'task{reused["task_id"]:02d}_episode{reused["episode_index"]:06d}'
        link.symlink_to(Path(reused['asset_dir']),target_is_directory=True)
    try:
        from bind_egl_cuda import bind_egl_to_current_cuda
        result['GPU_binding']=bind_egl_to_current_cuda(output/'GPU_binding')
        from robosuite.utils.binding_utils import MjSim,MjRenderContextOffscreen
        from robosuite.utils.transform_utils import mat2quat,quat2axisangle
        import mujoco
        import cv2
        assert mujoco.__version__=='2.3.7'
        robot_assets=Path(importlib.util.find_spec('robosuite').origin).parent
        libero_assets=ROOT/'phase1/vendor/LIBERO/libero/libero/assets'
        physical=['body_mass','body_inertia','body_pos','body_quat','geom_pos','geom_quat','geom_size','geom_friction',
                  'geom_solref','geom_solimp','geom_type','geom_matid','jnt_pos','jnt_axis','jnt_range','dof_damping',
                  'dof_armature','cam_pos','cam_quat','cam_fovy','actuator_gainprm','actuator_biasprm']
        for selected in plan['selections']:
            if selected['task_id'] in {r['task_id'] for r in plan['reused_completed_tasks']}:continue
            task_output=output/f'task{selected["task_id"]:02d}_episode{selected["episode_index"]:06d}';task_output.mkdir()
            text=rebase(Path(selected['XML_path']).read_text(),robot_assets,libero_assets)
            (task_output/'rebased_model.xml').write_text(text)
            sims=[MjSim.from_xml_string(text) for _ in range(2)];models=[sim.model._model for sim in sims]
            left,right=models
            assert all(np.array_equal(getattr(left,n),getattr(right,n)) for n in physical)
            assert left.opt.timestep==right.opt.timestep and np.array_equal(left.opt.gravity,right.opt.gravity)
            # Living/study support meshes have unnamed visual geoms. Select
            # exactly one fixed body+material, never a task object or score.
            rule=plan['support_surface_rules'][str(selected['task_id'])]
            body_name,material_name=rule['body_name'],rule['material_name']
            body_id=mujoco.mj_name2id(left,mujoco.mjtObj.mjOBJ_BODY,body_name)
            material_id=mujoco.mj_name2id(left,mujoco.mjtObj.mjOBJ_MATERIAL,material_name)
            assert body_id>=0 and material_id>=0
            candidates=np.flatnonzero((left.geom_bodyid==body_id)&(left.geom_matid==material_id)&(left.geom_group==1))
            assert len(candidates)==1
            gid=int(candidates[0]);assert left.geom_contype[gid]==0 and left.geom_conaffinity[gid]==0
            texture=int(left.mat_texid[int(left.geom_matid[gid])]);assert texture>=0
            user_ids=[i for i in range(left.ngeom) if left.geom_matid[i]>=0 and int(left.mat_texid[int(left.geom_matid[i])])==texture]
            assert user_ids==[gid]
            users=[dict(geom_id=gid,geom_name=mujoco.mj_id2name(left,mujoco.mjtObj.mjOBJ_GEOM,gid),body=body_name,material=material_name)]
            start=int(left.tex_adr[texture]);height=int(left.tex_height[texture]);width=int(left.tex_width[texture]);count=height*width*3
            right.tex_rgb[:]=left.tex_rgb
            rng=np.random.default_rng(plan['texture_seed']);colors=rng.integers(35,225,size=(2,3),dtype=np.uint8)
            yy,xx=np.indices((height,width));generated=colors[((yy//16+xx//16)%2).astype(np.int64)]
            right.tex_rgb[start:start+count]=generated.reshape(-1)
            delta=right.tex_rgb!=left.tex_rgb
            assert not delta[:start].any() and not delta[start+count:].any() and delta[start:start+count].any()
            assert all(np.array_equal(getattr(left,n),getattr(right,n)) for n in physical)
            contexts=[MjRenderContextOffscreen(sim,device_id=-1,max_width=256,max_height=256) for sim in sims]
            for context in contexts:context.vopt.geomgroup[0]=0;context.vopt.geomgroup[1]=1
            with np.load(selected['arrays_path']) as values:states=values['raw_simulator_states'].copy();indices=values['converted_to_raw_action_indices'].copy()
            images={};metrics=[];proprio=[]
            for frame in selected['frames']:
                flat=states[int(indices[frame])];assert len(flat)==1+left.nq+left.nv
                for sim in sims:sim.set_state_from_flattened(flat);sim.forward()
                for name in ['qpos','qvel','xpos','xmat','site_xpos','site_xmat','cam_xpos','cam_xmat']:
                    assert np.array_equal(getattr(sims[0].data._data,name),getattr(sims[1].data._data,name))
                vectors=[]
                for sim in sims:
                    position=sim.data.get_site_xpos('gripper0_grip_site').copy()
                    orientation=quat2axisangle(mat2quat(sim.data.get_body_xmat('robot0_right_hand')))
                    fingers=[sim.data.get_joint_qpos(name) for name in sorted(n for n in sim.model.joint_names if n and 'finger_joint' in n)]
                    vectors.append(np.concatenate([position,orientation,np.asarray(fingers).reshape(-1)]).astype(np.float32))
                assert vectors[0].shape==(8,) and np.array_equal(*vectors);proprio.append(vectors[0])
                for camera in plan['cameras']:
                    RGB=[];seg=[]
                    for condition,sim,context in zip(['clean','table_changed'],sims,contexts):
                        context.gl_ctx.make_current()
                        rgb=np.ascontiguousarray(sim.render(width=256,height=256,camera_name=camera)[::-1,::-1])
                        segment=np.ascontiguousarray(sim.render(width=256,height=256,camera_name=camera,segmentation=True)[::-1,::-1])
                        RGB.append(rgb);seg.append(segment);name=f'frame{frame}_{camera}_{condition}'
                        images[name]=rgb;Image.fromarray(rgb).save(task_output/(name+'.png'))
                    assert np.array_equal(*seg)
                    # Native robosuite segmentation columns are (object TYPE, ID).
                    mask=(seg[0][:,:,0]==int(mujoco.mjtObj.mjOBJ_GEOM))&(seg[0][:,:,1]==gid)
                    dilated=cv2.dilate(mask.astype(np.uint8),np.ones((5,5),np.uint8)).astype(bool)
                    changed=np.max(np.abs(RGB[0].astype(np.int16)-RGB[1].astype(np.int16)),axis=-1)>1
                    images[f'frame{frame}_{camera}_table_mask']=mask.astype(np.uint8)
                    metrics.append(dict(frame=frame,raw_state_index=int(indices[frame]),camera=camera,table_pixels=int(mask.sum()),
                                        changed_pixels=int(changed.sum()),changed_pixels_outside_dilated_table=int((changed&~dilated).sum()),
                                        mean_RGB_abs_change=float(np.abs(RGB[0].astype(float)-RGB[1].astype(float)).mean())))
                assert all(sim.data.time==flat[0] for sim in sims)
            np.savez_compressed(task_output/'native_images.npz',**images,proprio=np.stack(proprio))
            assert len(metrics)==6 and any(row['changed_pixels']>0 for row in metrics)
            result['tasks'].append(dict(task_id=selected['task_id'],episode_index=selected['episode_index'],instruction=selected['instruction'],
                                        frames=selected['frames'],model_nq_nv=[left.nq,left.nv],physics_camera_proprio_exact=True,
                                        segmentation_exact=True,texture_users=users,metrics=metrics,asset_dir=str(task_output)))
            result['RGB_images']+=12
            (output/'progress.json').write_text(json.dumps(result,indent=2)+'\n')
            print(json.dumps(dict(task_id=selected['task_id'],status='completed_native_pairs',RGB_images=12)),flush=True)
            for sim in sims:sim.free()
            del contexts,sims,models,left,right,context,sim
            gc.collect()
        result.update(status='completed_native10_pair_fidelity',all10_native_physics_camera_proprio_exact=True,
                      native_policy_transform='MjSim.render RGB[::-1,::-1], per unchanged evaluators',
                      full_OffScreenEnv_observation_equality_verified=False,
                      note='Fixed representative train poses only. Texture may change reflected pixels outside table masks. This is not original LeRobot pixel equality or a policy-training/control result.')
    except Exception as error:
        import traceback
        result.update(status='failed_native10_probe',error_type=type(error).__name__,local_error=str(error)[:800],traceback=traceback.format_exc());raise
    finally:
        result['finished_UTC']=datetime.datetime.now(datetime.timezone.utc).isoformat()
        target.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k!='tasks'}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--prepare',action='store_true');parser.add_argument('--check-only',action='store_true');args=parser.parse_args()
    if args.prepare:prepare()
    elif args.check_only:gate();print('Native10 source/allocation checks passed before GPU imports')
    else:run()
