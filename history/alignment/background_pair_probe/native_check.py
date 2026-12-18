"""Check native robosuite rendering and evaluator flips at the same raw states."""
import argparse
import datetime
import json
import os
from pathlib import Path
import sys
from .render import BASE, ROOT, sha, digest, gate as original_gate


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--check-only',action='store_true');args=parser.parse_args()
    original_gate()
    plan=json.loads((BASE/'evidence/native_plan.json').read_text())
    assert digest({k:v for k,v in plan.items() if k!='identity_sha256'})==plan['identity_sha256']
    for name,expected in plan['sources'].items():assert sha(ROOT/name)==expected,name
    assert 'mujoco' not in sys.modules and 'torch' not in sys.modules
    if args.check_only:
        print('Native-render fidelity source/allocation passed before CUDA/GL');return
    import numpy as np
    from PIL import Image
    previous=json.loads((BASE/'evidence/result.json').read_text())
    source=Path(previous['asset_dir']);assets=source.parent/'native_pipeline_attempt0';assets.mkdir(exist_ok=True)
    assert not (assets/'native_images.npz').exists()
    result=dict(status='started',job_id=os.environ['SLURM_JOB_ID'],plan_sha256=plan['identity_sha256'],
        new_rollouts=0,new_training_updates=0,physics_time_stepped=False,
        original_LeRobot_RGB_correspondence_verified=False,admitted_to_training=False,asset_dir=str(assets))
    try:
        from bind_egl_cuda import bind_egl_to_current_cuda
        result['GPU_binding']=bind_egl_to_current_cuda(assets/'GPU_binding')
        from robosuite.utils.binding_utils import MjSim,MjRenderContextOffscreen
        from robosuite.utils.transform_utils import mat2quat,quat2axisangle
        import mujoco
        text=(source/'rebased_model.xml').read_text();sims=[MjSim.from_xml_string(text) for _ in range(2)]
        models=[sim.model._model for sim in sims]
        gid=mujoco.mj_name2id(models[0],mujoco.mjtObj.mjOBJ_GEOM,'table_visual')
        texture=int(models[0].mat_texid[int(models[0].geom_matid[gid])]);start=int(models[0].tex_adr[texture])
        with np.load(source/'texture.npz') as values:
            original=values['original'].copy();generated=values['generated'].copy()
        assert np.array_equal(models[0].tex_rgb[start:start+len(original)],original)
        models[1].tex_rgb[:]=models[0].tex_rgb
        models[1].tex_rgb[start:start+generated.size]=generated.reshape(-1)
        contexts=[MjRenderContextOffscreen(sim,device_id=-1,max_width=256,max_height=256) for sim in sims]
        for context in contexts:context.vopt.geomgroup[0]=0;context.vopt.geomgroup[1]=1
        cached=json.loads((ROOT/'alignment/counterfactual_data_audit/candidate_arrays_result.json').read_text())
        with np.load(Path(cached['asset_dir'])/'candidate_arrays.npz') as values:
            states=values['raw_simulator_states'].copy();mapping=values['raw_action_indices'].copy()
        with np.load(source/'images.npz') as values:old={k:values[k].copy() for k in values.files}
        transforms={'identity':lambda x:x,'vertical':lambda x:x[::-1],'horizontal':lambda x:x[:,::-1],'both':lambda x:x[::-1,::-1]}
        images={};rows=[];proprio=[]
        for frame in plan['fixed_frames']:
            flat=states[int(mapping[frame])]
            for sim in sims:sim.set_state_from_flattened(flat);sim.forward()
            for name in ['qpos','qvel','xpos','xmat','site_xpos','site_xmat','cam_xpos','cam_xmat']:
                assert np.array_equal(getattr(sims[0].data._data,name),getattr(sims[1].data._data,name))
            state_vectors=[]
            for sim in sims:
                position=sim.data.get_site_xpos('gripper0_grip_site').copy()
                rotation=quat2axisangle(mat2quat(sim.data.get_body_xmat('robot0_right_hand')))
                fingers=[sim.data.get_joint_qpos(name) for name in sorted(n for n in sim.model.joint_names if n and 'finger_joint' in n)]
                assert len(fingers)==2
                state_vectors.append(np.concatenate([position,rotation,np.asarray(fingers).reshape(-1)]).astype(np.float32))
            assert state_vectors[0].shape==(8,) and np.array_equal(*state_vectors)
            proprio.append(state_vectors[0])
            for camera in plan['cameras']:
                for condition,sim,context in zip(['clean','table_changed'],sims,contexts):
                    context.gl_ctx.make_current()
                    raw=sim.render(width=256,height=256,camera_name=camera)
                    # Exactly the source transformation used by both rollout evaluators.
                    policy=np.ascontiguousarray(raw[::-1,::-1]);name=f'frame{frame}_{camera}_{condition}'
                    images[name]=policy;Image.fromarray(policy).save(assets/(name+'.png'))
                    metrics={}
                    for transform,function in transforms.items():
                        delta=policy.astype(np.int16)-function(old[name]).astype(np.int16)
                        metrics[transform]=dict(MAE=float(np.abs(delta).mean()),max_abs=int(np.abs(delta).max()),exact=bool(np.array_equal(policy,function(old[name]))))
                    rows.append(dict(frame=frame,camera=camera,condition=condition,flip_metrics=metrics))
            assert all(sim.data.time==flat[0] for sim in sims)
        exact=[name for name in transforms if all(row['flip_metrics'][name]['exact'] for row in rows)]
        near=[name for name in transforms if all(row['flip_metrics'][name]['max_abs']<=1 and row['flip_metrics'][name]['MAE']<=.001 for row in rows)]
        np.savez_compressed(assets/'native_images.npz',**images,proprio=np.stack(proprio))
        result.update(status='completed_native_wrapper_fidelity_measurement',RGB_images=12,metrics=rows,
            consistent_exact_direct_to_native_policy_flip=exact,consistent_rounding_tolerance_flip=near,
            native_wrapper_state_and_camera_arrays_exact=True,native_proprio_pair_exact=True,
            image_transform='native MjSim.render output[::-1,::-1], per run_diagnostic.py and evaluate_plus.py',
            full_OffScreenEnv_observation_equality_verified=False,
            note='Native rendering and evaluator image transformation measured, not original dataset RGB correspondence. Data-domain/action-label controls and broader train-only mapping remain prerequisites for a policy-training experiment.')
    except Exception as error:
        import traceback
        result.update(status='failed_native_wrapper_fidelity_check',error_type=type(error).__name__,local_error=str(error)[:1200],traceback=traceback.format_exc());raise
    finally:
        (BASE/'evidence/native_result.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)


if __name__=='__main__':main()
