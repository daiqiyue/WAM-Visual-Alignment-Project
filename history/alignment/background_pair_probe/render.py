"""Render both sides anew at identical raw states; never claim a LeRobot join."""
import argparse
import datetime
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[1]


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def digest(value): return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def gate():
    plan = json.loads((BASE / 'evidence/plan.json').read_text())
    assert digest({k:v for k,v in plan.items() if k != 'identity_sha256'}) == plan['identity_sha256']
    for name, expected in plan['sources'].items(): assert sha(ROOT / name) == expected, name
    from v8.continue_budgeted import check_allocation
    check_allocation({'GPU_caps_seconds': {'training': 1800}}, 'full')
    fields = dict(s.split('=',1) for s in subprocess.check_output(['scontrol','show','job','-o',os.environ['SLURM_JOB_ID']], text=True, timeout=15).split() if '=' in s)
    assert fields['Account']=='ece' and fields['Partition']=='coe-gpu' and fields['QOS']=='coe-ice'
    assert fields.get('Restarts','0')=='0' and 'torch' not in sys.modules and 'mujoco' not in sys.modules
    return plan


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--check-only',action='store_true');args=parser.parse_args()
    plan=gate()
    if args.check_only:
        print('Renderer probe source/allocation passed before CUDA/GL imports');return
    import numpy as np
    from PIL import Image
    config=json.loads((ROOT/'alignment/v6/storage.json').read_text())
    assets=Path(config['assets_root'])/'data_provenance/background_pair_probe_20261108/attempt0'
    assets.mkdir(parents=True,exist_ok=True)
    assert not (assets/'images.npz').exists()
    previous=json.loads((ROOT/'alignment/counterfactual_data_audit/candidate_arrays_result.json').read_text())
    source=Path(previous['asset_dir'])
    result=dict(status='started',job_id=os.environ['SLURM_JOB_ID'],plan_sha256=plan['identity_sha256'],
        new_training_updates=0,new_rollouts=0,physics_time_stepped=False,
        original_LeRobot_RGB_correspondence_verified=False,native_policy_RGB_pipeline_verified=False,
        admitted_to_training=False,asset_dir=str(assets))
    try:
        from bind_egl_cuda import bind_egl_to_current_cuda
        result['GPU_binding']=bind_egl_to_current_cuda(assets/'GPU_binding')
        import mujoco
        assert mujoco.__version__=='2.3.7'
        robot_assets=Path(importlib.util.find_spec('robosuite').origin).parent
        libero_assets=ROOT/'phase1/vendor/LIBERO/libero/libero/assets'
        xml=ET.fromstring((source/'raw_model.xml').read_text());rebased=0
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
            element.set('file',str(candidate));rebased+=1
        text=ET.tostring(xml,encoding='unicode');(assets/'rebased_model.xml').write_text(text)
        models=[mujoco.MjModel.from_xml_string(text) for _ in range(2)]
        left,right=models
        physics=['body_mass','body_inertia','body_pos','body_quat','geom_pos','geom_quat','geom_size',
                 'geom_friction','geom_solref','geom_solimp','geom_type','geom_matid','jnt_pos','jnt_axis',
                 'jnt_range','dof_damping','dof_armature','cam_pos','cam_quat','cam_fovy','actuator_gainprm','actuator_biasprm']
        assert all(np.array_equal(getattr(left,n),getattr(right,n)) for n in physics)
        assert left.opt.timestep==right.opt.timestep and np.array_equal(left.opt.gravity,right.opt.gravity)
        gid=mujoco.mj_name2id(left,mujoco.mjtObj.mjOBJ_GEOM,'table_visual');assert gid>=0
        material=int(left.geom_matid[gid]);assert material>=0
        texture=int(left.mat_texid[material]);assert texture>=0
        users=[mujoco.mj_id2name(left,mujoco.mjtObj.mjOBJ_GEOM,i) for i in range(left.ngeom)
               if left.geom_matid[i]>=0 and int(left.mat_texid[int(left.geom_matid[i])])==texture]
        assert users==['table_visual'],users
        # Synchronize any compiler-generated random textures before one mutation.
        right.tex_rgb[:]=left.tex_rgb
        start=int(left.tex_adr[texture]);height=int(left.tex_height[texture]);width=int(left.tex_width[texture])
        count=height*width*3
        rng=np.random.default_rng(plan['texture_seed']);colors=rng.integers(35,225,size=(2,3),dtype=np.uint8)
        yy,xx=np.indices((height,width));checker=((yy//16+xx//16)%2).astype(np.int64)
        generated=colors[checker];original=left.tex_rgb[start:start+count].copy()
        right.tex_rgb[start:start+count]=generated.reshape(-1)
        delta=right.tex_rgb!=left.tex_rgb
        assert not delta[:start].any() and not delta[start+count:].any() and delta[start:start+count].any()
        assert all(np.array_equal(getattr(left,n),getattr(right,n)) for n in physics)
        np.savez_compressed(assets/'texture.npz',original=original,generated=generated)
        data=[mujoco.MjData(m) for m in models]
        cameras=plan['cameras']
        assert all(mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_CAMERA,c)>=0 for m in models for c in cameras)
        renders=[mujoco.Renderer(m,height=256,width=256) for m in models]
        option=mujoco.MjvOption();option.geomgroup[0]=0;option.geomgroup[1]=1
        with np.load(source/'candidate_arrays.npz') as values:
            states=values['raw_simulator_states'].copy();mapping=values['raw_action_indices'].copy()
        images={};metrics=[]
        for frame in plan['fixed_frames']:
            index=int(mapping[frame]);flat=states[index]
            assert len(flat)==1+left.nq+left.nv
            for model,d in zip(models,data):
                d.time=float(flat[0]);d.qpos[:]=flat[1:1+model.nq];d.qvel[:]=flat[1+model.nq:]
                mujoco.mj_forward(model,d)
            arrays=['qpos','qvel','xpos','xmat','site_xpos','site_xmat','cam_xpos','cam_xmat']
            assert data[0].time==data[1].time==flat[0]
            assert all(np.array_equal(getattr(data[0],n),getattr(data[1],n)) for n in arrays)
            for camera in cameras:
                rgb=[];segments=[]
                for condition,renderer,d in zip(['clean','table_changed'],renders,data):
                    renderer._gl_context.make_current()
                    renderer._segmentation_rendering=False
                    renderer.update_scene(d,camera=camera,scene_option=option)
                    image=renderer.render().copy();assert image.shape==(256,256,3)
                    renderer.enable_segmentation_rendering();seg=renderer.render().copy()
                    renderer._segmentation_rendering=False
                    rgb.append(image);segments.append(seg)
                    name=f'frame{frame}_{camera}_{condition}'
                    images[name]=image;Image.fromarray(image).save(assets/(name+'.png'))
                assert np.array_equal(segments[0],segments[1])
                mask=(segments[0][:,:,0]==gid)&(segments[0][:,:,1]==int(mujoco.mjtObj.mjOBJ_GEOM))
                import cv2
                dilated=cv2.dilate(mask.astype(np.uint8),np.ones((5,5),np.uint8)).astype(bool)
                difference=np.max(np.abs(rgb[0].astype(np.int16)-rgb[1].astype(np.int16)),axis=-1)
                changed=difference>1
                images[f'frame{frame}_{camera}_table_mask']=mask.astype(np.uint8)
                metrics.append(dict(frame=frame,raw_state_index=index,camera=camera,
                    all_physical_state_and_camera_arrays_exact=True,segmentation_exact=True,
                    table_pixels=int(mask.sum()),RGB_changed_pixels=int(changed.sum()),
                    changed_pixels_outside_table_mask_dilated2=int((changed&~dilated).sum()),
                    mean_RGB_abs_change=float(np.abs(rgb[0].astype(float)-rgb[1].astype(float)).mean())))
            assert all(d.time==flat[0] for d in data)
        np.savez_compressed(assets/'images.npz',**images)
        assert len(metrics)==6 and any(m['RGB_changed_pixels']>0 for m in metrics)
        result.update(status='completed_model_level_pairs_physics_exact_native_pipeline_unverified',
            frames=plan['fixed_frames'],views=cameras,RGB_images=12,metrics=metrics,
            modified_texture_id=texture,modified_texture_users=users,asset_files_rebased=rebased,
            model_nq_nv=[left.nq,left.nv],mujoco_version=mujoco.__version__,
            exact_physics_and_camera_checks=True,no_physics_steps=True,
            note='Both images are newly rendered. This does not repair the old raw-state/LeRobot-RGB mismatch or prove native-policy preprocessing fidelity. No pairs admitted to training.')
    except Exception as error:
        import traceback
        result.update(status='failed_render_pair_probe',error_type=type(error).__name__,local_error=str(error)[:1200],traceback=traceback.format_exc())
        raise
    finally:
        (BASE/'evidence/result.json').write_text(json.dumps(result,indent=2)+'\n')
        print(json.dumps(result),flush=True)


if __name__=='__main__':main()
