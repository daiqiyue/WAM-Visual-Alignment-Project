"""Generate both image conditions through the actual unmodified LIBERO env.

Keep the environment's canonical state, postprocessing and quaternion convention.
No step, policy, teacher or original-LeRobot RGB correspondence is involved.
"""
import argparse
import datetime
import json
import os
from pathlib import Path
import sys
from .cache import BASE, ROOT, sha, digest

PLAN=BASE/'evidence/environment_pairs_isolated2_plan.json'


def prepare():
    assert not PLAN.exists()
    (BASE/'evidence/environment_pairs_isolated2').mkdir(parents=True,exist_ok=True)
    original_path=BASE/'evidence/native10_plan.json';original=json.loads(original_path.read_text())
    layout_path=BASE/'evidence/layout_CPU_retry_result.json';layout=json.loads(layout_path.read_text())
    assert layout['status']=='completed_CPU_support_surface_layout'
    storage_path=ROOT/'alignment/v6/storage.json';storage=json.loads(storage_path.read_text())
    sources=[Path(__file__),BASE/'environment_pairs_aggregate2.py',BASE/'environment_pairs_aggregate2.sbatch',BASE/'evidence/environment_pairs_retry_result.json',BASE/'environment_pairs_isolated2.sbatch',BASE/'cache.py',original_path,layout_path,storage_path,
             BASE/'evidence/environment_contract_retry3_result.json',ROOT/'phase1/configs/libero/config.yaml',
             ROOT/'alignment/scripts/bind_egl_cuda.py',ROOT/'alignment/v8/continue_budgeted.py',
             ROOT/'phase1/vendor/LIBERO/libero/libero/envs/env_wrapper.py',
             ROOT/'phase1/vendor/LIBERO/libero/libero/envs/bddl_base_domain.py',
             ROOT/'phase1/envs/models/lib/python3.10/site-packages/robosuite/robots/single_arm.py']
    for row in original['selections']:sources.extend([Path(row['arrays_path']),Path(row['XML_path'])])
    plan=dict(status='planned_actual_environment_pair_probe',created_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),
              selections=original['selections'],support_surface_rules=layout['rules'],texture_seed=original['texture_seed'],
              original_native_asset_dir=json.loads((BASE/'evidence/native10_retry2_result.json').read_text())['asset_dir'],
              asset_dir=str(Path(storage['assets_root'])/'data_provenance/background_environment_pairs_20261108/isolated_attempt1'),
              fixed_metrics=['raw_vs_canonical_state_max_abs','exact_clean_changed_restored_physics','exact_proprio','manual_native_quaternion_proprio_max_abs','exact_clean_RGB_restore','outside_texture_RGB_byte_changes'],
              state_drift_acceptance='Raw-to-environment canonicalization <=1e-12; both image conditions exactly equal canonical state. Larger drift blocks training.',
              source_of_RGB_proprio='Unmodified OffScreenRenderEnv.set_init_state plus actual policy observable transformations. No matrix-to-quaternion substitute.',
              no_steps=True,new_training_updates=0,new_rollouts=0,user_GPU_hour_cap=None,
              sources={str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p):sha(p) for p in sources})
    plan['identity_sha256']=digest(plan);PLAN.write_text(json.dumps(plan,indent=2)+'\n')
    print(json.dumps(dict(status=plan['status'],states=30,RGB_images=180,identity_sha256=plan['identity_sha256'])))


def gate():
    assert os.environ.get('LIBERO_CONFIG_PATH')==str(ROOT/'phase1/configs/libero')
    plan=json.loads(PLAN.read_text());assert digest({k:v for k,v in plan.items() if k!='identity_sha256'})==plan['identity_sha256']
    for name,expected in plan['sources'].items():assert sha(ROOT/name)==expected,name
    assert 'torch' not in sys.modules and 'mujoco' not in sys.modules
    from v8.continue_budgeted import check_allocation
    check_allocation({'GPU_caps_seconds':{'training':1800}},'full')
    return plan


def run(selected_task):
    plan=gate();assert selected_task in range(10);target=BASE/f'evidence/environment_pairs_isolated2/task{selected_task:02d}_result.json';assert not target.exists()
    import numpy as np
    from PIL import Image
    output=Path(plan['asset_dir'])/f'task{selected_task:02d}';output.mkdir(parents=True,exist_ok=False)
    result=dict(status='running',job_id=os.environ['SLURM_JOB_ID'],plan_sha256=plan['identity_sha256'],asset_dir=str(output),
                new_training_updates=0,new_rollouts=0,physics_time_stepped=False,rows=[],admitted_to_training=False,
                original_LeRobot_RGB_or_proprio_join_verified=False)
    try:
        from bind_egl_cuda import bind_egl_to_current_cuda
        result['GPU_binding']=bind_egl_to_current_cuda(output/'GPU_binding')
        sys.path.insert(0,str(ROOT/'phase1/vendor/LIBERO'))
        from libero.libero import benchmark,get_libero_path
        from libero.libero.envs import OffScreenRenderEnv
        from robosuite.utils.transform_utils import quat2axisangle,convert_quat,mat2quat
        import mujoco
        suite=benchmark.get_benchmark_dict()['libero_10']()
        def proprio(obs):
            return np.concatenate([obs['robot0_eef_pos'],quat2axisangle(obs['robot0_eef_quat']),obs['robot0_gripper_qpos']]).astype(np.float32)
        def views(obs):
            return {camera:np.ascontiguousarray(obs[key][::-1,::-1]) for camera,key in [('agentview','agentview_image'),('robot0_eye_in_hand','robot0_eye_in_hand_image')]}
        for selected in plan['selections']:
            if selected['task_id']!=selected_task:continue
            old_dir=Path(plan['original_native_asset_dir'])/f'task{selected["task_id"]:02d}_episode{selected["episode_index"]:06d}'
            with np.load(selected['arrays_path']) as values:states=values['raw_simulator_states'].copy();indices=values['converted_to_raw_action_indices'].copy()
            task_id=next(i for i in range(suite.n_tasks) if suite.get_task(i).language.lower().strip()==selected['instruction'].lower().strip());task=suite.get_task(task_id)
            np.random.seed(20261108+selected['task_id'])
            env=OffScreenRenderEnv(bddl_file_name=str(Path(get_libero_path('bddl_files'))/task.problem_folder/task.bddl_file),camera_heights=256,camera_widths=256)
            try:
                env.seed(20261108+selected['task_id']);env.reset();env.reset_from_xml_string((old_dir/'rebased_model.xml').read_text())
                sim=env.sim;model=sim.model._model;rule=plan['support_surface_rules'][str(selected['task_id'])]
                if 'geom_name' in rule:gid=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_GEOM,rule['geom_name'])
                else:
                    bid=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,rule['body_name']);mid=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_MATERIAL,rule['material_name'])
                    candidates=np.flatnonzero((model.geom_bodyid==bid)&(model.geom_matid==mid)&(model.geom_group==1));assert len(candidates)==1;gid=int(candidates[0])
                assert gid>=0
                texture=int(model.mat_texid[int(model.geom_matid[gid])]);assert texture>=0
                users=[i for i in range(model.ngeom) if model.geom_matid[i]>=0 and int(model.mat_texid[int(model.geom_matid[i])])==texture];assert users==[gid]
                start=int(model.tex_adr[texture]);height=int(model.tex_height[texture]);width=int(model.tex_width[texture]);count=height*width*3
                original=model.tex_rgb[start:start+count].copy()
                rng=np.random.default_rng(plan['texture_seed']);colors=rng.integers(35,225,size=(2,3),dtype=np.uint8)
                yy,xx=np.indices((height,width));generated=colors[((yy//16+xx//16)%2).astype(np.int64)].reshape(-1)
                context=sim._render_context_offscreen
                def upload_texture():
                    context.gl_ctx.make_current()
                    mujoco.mjr_uploadTexture(model,context.con,texture)
                images={};vectors=[]
                for frame in selected['frames']:
                    model.tex_rgb[start:start+count]=original;upload_texture()
                    flat=states[int(indices[frame])];obs=env.set_init_state(flat);canonical=env.get_sim_state().copy()
                    clean_RGB=views(obs);clean_proprio=proprio(obs);vectors.append(clean_proprio)
                    raw_drift=np.abs(canonical-flat);raw_max=float(raw_drift.max())
                    snapshot={name:getattr(sim.data._data,name).copy() for name in ['qpos','qvel','xpos','xmat','site_xpos','site_xmat','cam_xpos','cam_xmat']}
                    visual={name:getattr(model,name).copy() for name in ['geom_rgba','site_rgba','mat_rgba','mat_emission']}
                    texture_before=model.tex_rgb.copy()
                    hand=env.robots[0].robot_model.eef_name
                    direct_quat=convert_quat(sim.data.get_body_xquat(hand),to='xyzw')
                    direct=np.concatenate([sim.data.site_xpos[env.robots[0].eef_site_id],quat2axisangle(direct_quat),sim.data.qpos[env.robots[0]._ref_gripper_joint_pos_indexes]]).astype(np.float32)
                    manual_error=float(np.abs(direct-clean_proprio).max())
                    if selected['task_id']==0 and frame==selected['frames'][0]:
                        np.savez_compressed(output/'quaternion_minimal_reproduction.npz',native_quaternion_xyzw=direct_quat,
                                            matrix_quaternion_xyzw=mat2quat(sim.data.get_body_xmat(hand)),actual_policy_proprio=clean_proprio,manual_native_proprio=direct)
                    model.tex_rgb[start:start+count]=generated;upload_texture()
                    env._update_observables(force=True);changed=env.env._get_observations();changed_RGB=views(changed);changed_proprio=proprio(changed)
                    physics_exact=bool(np.array_equal(env.get_sim_state(),canonical) and all(np.array_equal(getattr(sim.data._data,n),a) for n,a in snapshot.items()))
                    visual_exact=bool(all(np.array_equal(getattr(model,n),a) for n,a in visual.items()))
                    byte_changes=model.tex_rgb!=texture_before
                    outside_texture_changes=int(byte_changes[:start].sum()+byte_changes[start+count:].sum())
                    model.tex_rgb[start:start+count]=original;upload_texture()
                    env._update_observables(force=True);restored=env.env._get_observations();restored_RGB=views(restored)
                    restored_state_exact=bool(np.array_equal(env.get_sim_state(),canonical) and all(np.array_equal(getattr(sim.data._data,n),a) for n,a in snapshot.items()))
                    restored_RGB_exact=all(np.array_equal(clean_RGB[c],restored_RGB[c]) for c in clean_RGB)
                    proprio_exact=bool(np.array_equal(clean_proprio,changed_proprio) and np.array_equal(clean_proprio,proprio(restored)))
                    for condition,RGB in [('clean',clean_RGB),('table_changed',changed_RGB),('restored_clean',restored_RGB)]:
                        for camera,image in RGB.items():
                            key=f'frame{frame}_{camera}_{condition}';images[key]=image
                            Image.fromarray(image).save(output/f'task{selected["task_id"]:02d}_{key}.png')
                    result['rows'].append(dict(task_id=selected['task_id'],LIBERO_task_id=task_id,episode_index=selected['episode_index'],frame=frame,
                                               raw_canonical_max_abs_drift=raw_max,raw_canonical_changed_indices=np.flatnonzero(raw_drift).tolist(),
                                               exact_condition_physics=physics_exact,exact_other_visual_fields=visual_exact,exact_proprio=proprio_exact,
                                               manual_native_quaternion_proprio_max_abs=manual_error,exact_restore_state=restored_state_exact,
                                               exact_restore_RGB=restored_RGB_exact,outside_texture_RGB_byte_changes=outside_texture_changes,
                                               image_changed_pixels={c:int(np.any(clean_RGB[c]!=changed_RGB[c],axis=-1).sum()) for c in clean_RGB}))
                np.savez_compressed(output/f'task{selected["task_id"]:02d}_environment_pairs.npz',**images,proprio=np.stack(vectors))
                print(json.dumps(dict(task_id=selected['task_id'],status='completed_actual_environment_pairs',states=3)),flush=True)
            finally:env.close()
        assert len(result['rows'])==3
        passed=all(row['raw_canonical_max_abs_drift']<=1e-12 and row['exact_condition_physics'] and row['exact_other_visual_fields'] and row['exact_proprio'] and
                   row['manual_native_quaternion_proprio_max_abs']<=1e-6 and row['exact_restore_state'] and row['exact_restore_RGB'] and row['outside_texture_RGB_byte_changes']==0 for row in result['rows'])
        result.update(status='completed_actual_environment_pair_probe',fixed_contract_pass=passed,actual_environment_states=3,RGB_images=18,
                      full_environment_observables_used=True,corrected_generator_only=True,
                      scope='New-data backend correctness only. All original policies/results unchanged; original LeRobot correspondence remains unverified. Training-cache admission also needs per-window action/mask checks.')
    except Exception as error:
        import traceback
        result.update(status='failed_actual_environment_pair_probe',error_type=type(error).__name__,local_error=str(error)[:900],traceback=traceback.format_exc());raise
    finally:
        result['finished_UTC']=datetime.datetime.now(datetime.timezone.utc).isoformat();target.write_text(json.dumps(result,indent=2)+'\n')
        print(json.dumps({k:v for k,v in result.items() if k not in ['rows','GPU_binding']}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--prepare',action='store_true');parser.add_argument('--check-only',action='store_true');parser.add_argument('--task-id',type=int);args=parser.parse_args()
    if args.prepare:prepare()
    elif args.check_only:gate();print('Actual-environment pair source/allocation checks passed before GPU imports')
    else:run(args.task_id)
