"""Compile ten representative MuJoCo models on CPU; never create GL contexts."""
import importlib.util
import json
import os
from pathlib import Path
import sys
import xml.etree.ElementTree as ET
from .cache import BASE, ROOT, sha
from .native_probe import rebase


def main():
    assert os.environ.get('SLURM_JOB_ID') and os.environ.get('CUDA_VISIBLE_DEVICES')=='' and 'torch' not in sys.modules
    target=BASE/'evidence/layout_CPU_retry_result.json';assert not target.exists()
    import numpy as np
    import mujoco
    summary=json.loads((BASE/'evidence/summary.json').read_text())
    plan=json.loads((BASE/'evidence/native10_plan.json').read_text())
    robot_assets=Path(importlib.util.find_spec('robosuite').origin).parent
    libero_assets=ROOT/'phase1/vendor/LIBERO/libero/libero/assets'
    rules={str(i):dict(geom_name='table_visual') if i<4 else dict(body_name='living_room_table_col' if i<8 else 'living_room_table',material_name='living_room_table') if i<9 else dict(body_name='study_table',material_name='desk') for i in range(10)}
    static=[];compiled=[]
    for row in summary['rows']:
        xml=ET.fromstring(Path(row['XML_path']).read_text());rule=rules[str(row['task_id'])]
        if 'geom_name' in rule:candidates=[g for g in xml.iter('geom') if g.get('name')==rule['geom_name']]
        else:
            bodies=[b for b in xml.iter('body') if b.get('name')==rule['body_name']];assert len(bodies)==1
            candidates=[g for g in bodies[0].iter('geom') if g.get('material')==rule['material_name'] and g.get('group')=='1']
        assert len(candidates)==1 and candidates[0].get('contype')=='0' and candidates[0].get('conaffinity')=='0'
        static.append(dict(episode_index=row['episode_index'],task_id=row['task_id'],rule=rule,passed=True))
    for row in plan['selections']:
        model=mujoco.MjModel.from_xml_string(rebase(Path(row['XML_path']).read_text(),robot_assets,libero_assets));rule=rules[str(row['task_id'])]
        if 'geom_name' in rule:gid=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_GEOM,rule['geom_name'])
        else:
            bid=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,rule['body_name']);mid=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_MATERIAL,rule['material_name'])
            candidates=np.flatnonzero((model.geom_bodyid==bid)&(model.geom_matid==mid)&(model.geom_group==1));assert len(candidates)==1
            gid=int(candidates[0])
        assert gid>=0 and model.geom_contype[gid]==0 and model.geom_conaffinity[gid]==0
        texture=int(model.mat_texid[int(model.geom_matid[gid])]);assert texture>=0
        users=[i for i in range(model.ngeom) if model.geom_matid[i]>=0 and int(model.mat_texid[int(model.geom_matid[i])])==texture]
        assert users==[gid]
        compiled.append(dict(task_id=row['task_id'],episode_index=row['episode_index'],rule=rule,geom_id=gid,texture_id=texture,texture_user_ids=users,passed=True))
    result=dict(status='completed_CPU_support_surface_layout',CPU_job=os.environ['SLURM_JOB_ID'],XML_episodes_checked=len(static),models_compiled=len(compiled),
                rules=rules,compiled=compiled,static=static,GPU_seconds=0,GL_contexts_created=0,torch_imported='torch' in sys.modules,
                new_training_updates=0,new_rollouts=0,source_sha256=sha(Path(__file__)))
    target.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k not in ['static','compiled']},indent=2))


if __name__=='__main__':main()
