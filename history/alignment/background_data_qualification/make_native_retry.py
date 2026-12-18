"""Create reviewable versioned copies; never edit the failed frozen sources."""
from pathlib import Path
import ast
import json

BASE=Path(__file__).resolve().parent


def replace_once(text,old,new):
    assert text.count(old)==1,old
    return text.replace(old,new)


def main():
    output=BASE/'native_retry.py';assert not output.exists()
    text=(BASE/'native_probe.py').read_text()
    text=text.replace('native10_plan.json','native10_retry_plan.json').replace('native10_result.json','native10_retry_result.json').replace("BASE/'native_probe.sbatch'","BASE/'native_retry.sbatch'")
    text=replace_once(text,"assert summary['status']=='completed_all10_data_qualification'", """assert summary['status']=='completed_all10_data_qualification'
    failed_path=BASE/'evidence/native10_result.json';failed=json.loads(failed_path.read_text())
    assert failed['status']=='failed_native10_probe' and [r['task_id'] for r in failed['tasks']]==[0,1,2,3]
    assert failed['RGB_images']==48""")
    text=replace_once(text,"sources=[Path(__file__),BASE/'cache.py'", "sources=[Path(__file__),failed_path,BASE/'native_probe.py',BASE/'evidence/native10_plan.json',BASE/'cache.py'")
    text=replace_once(text,"for row in selections:sources.extend([Path(row['arrays_path']),Path(row['XML_path'])])", """for row in selections:sources.extend([Path(row['arrays_path']),Path(row['XML_path'])])
    for row in failed['tasks']:sources.extend([Path(row['asset_dir'])/'native_images.npz',Path(row['asset_dir'])/'rebased_model.xml'])""")
    text=replace_once(text,"selections=selections,cameras=", "reused_completed_tasks=failed['tasks'],reused_failed_job='6887675',selections=selections,cameras=")
    text=replace_once(text,"background_native10_probe_20261108/attempt0", "background_native10_probe_20261108/retry_attempt1")
    text=replace_once(text,"    try:\n        from bind_egl_cuda", """    result['tasks']=list(plan['reused_completed_tasks']);result['RGB_images']=48
    result['reused_previous_task_count']=4;result['new_task_count']=6
    for reused in plan['reused_completed_tasks']:
        link=output/f'task{reused["task_id"]:02d}_episode{reused["episode_index"]:06d}'
        link.symlink_to(Path(reused['asset_dir']),target_is_directory=True)
    try:
        from bind_egl_cuda""")
    text=replace_once(text,"        for selected in plan['selections']:\n", """        for selected in plan['selections']:
            if selected['task_id'] in {r['task_id'] for r in plan['reused_completed_tasks']}:continue
""")
    text=replace_once(text,"gid=mujoco.mj_name2id(left,mujoco.mjtObj.mjOBJ_GEOM,'table_visual');assert gid>=0", """# Living/study support meshes have unnamed visual geoms. Select
            # exactly one fixed body+material, never a task object or score.
            body_name,material_name=('living_room_table','living_room_table') if selected['task_id'] in [4,5,6,7,8] else ('study_table','desk')
            body_id=mujoco.mj_name2id(left,mujoco.mjtObj.mjOBJ_BODY,body_name)
            material_id=mujoco.mj_name2id(left,mujoco.mjtObj.mjOBJ_MATERIAL,material_name)
            assert body_id>=0 and material_id>=0
            candidates=np.flatnonzero((left.geom_bodyid==body_id)&(left.geom_matid==material_id)&(left.geom_group==1))
            assert len(candidates)==1
            gid=int(candidates[0]);assert left.geom_contype[gid]==0 and left.geom_conaffinity[gid]==0""")
    text=replace_once(text,"users=[mujoco.mj_id2name(left,mujoco.mjtObj.mjOBJ_GEOM,i) for i in range(left.ngeom)\n                   if left.geom_matid[i]>=0 and int(left.mat_texid[int(left.geom_matid[i])])==texture]\n            assert users==['table_visual']", """user_ids=[i for i in range(left.ngeom) if left.geom_matid[i]>=0 and int(left.mat_texid[int(left.geom_matid[i])])==texture]
            assert user_ids==[gid]
            users=[dict(geom_id=gid,geom_name=mujoco.mj_id2name(left,mujoco.mjtObj.mjOBJ_GEOM,gid),body=body_name,material=material_name)]""")
    ast.parse(text);output.write_text(text)
    batch=(BASE/'native_probe.sbatch').read_text().replace('background-native10-fidelity','background-native10-retry').replace('evidence/native10-%j.log','evidence/native10-retry-%j.log').replace('background_data_qualification.native_probe','background_data_qualification.native_retry')
    (BASE/'native_retry.sbatch').write_text(batch)
    output=BASE/'environment_contract_retry.py';assert not output.exists()
    text=(BASE/'environment_contract.py').read_text()
    for old,new in [('environment_contract_plan.json','environment_contract_retry_plan.json'),('environment_contract_result.json','environment_contract_retry_result.json'),('native10_plan.json','native10_retry_plan.json'),('native10_result.json','native10_retry_result.json'),("BASE/'environment_contract.sbatch'","BASE/'environment_contract_retry.sbatch'"),("BASE/'native_probe.py'","BASE/'native_retry.py'"),('from .native_probe import gate as parent_gate','from .native_retry import gate as parent_gate'),('environment_contract_attempt0','environment_contract_retry_attempt1')]:text=text.replace(old,new)
    ast.parse(text);output.write_text(text)
    batch=(BASE/'environment_contract.sbatch').read_text().replace('background-env-contract','background-env-contract-retry').replace('evidence/environment-%j.log','evidence/environment-retry-%j.log').replace('background_data_qualification.environment_contract','background_data_qualification.environment_contract_retry')
    (BASE/'environment_contract_retry.sbatch').write_text(batch)
    (BASE/'evidence/native_retry_scope.json').write_text(json.dumps(dict(cause='table_visual exists in kitchen only; living/study support visual geoms are unnamed',
        affected_scope='New data diagnostic only. No existing policy, training or rollout changed.',
        failed_GPU_job='6887675',failed_allocated_GPU_seconds=51,cancelled_never_started_dependency='6887708',
        new_tasks=[4,5,6,7,8,9],reused_tasks=[0,1,2,3],selection_and_texture_unchanged=True,
        geometry_rule={'living_room':'one group1 noncollision geom on body living_room_table with material living_room_table','study':'one group1 noncollision geom on body study_table with material desk'},
        no_original_source_or_result_overwrite=True),indent=2)+'\n')
    print('Versioned retry sources created; original source, error and48 images retained.')


if __name__=='__main__':main()
