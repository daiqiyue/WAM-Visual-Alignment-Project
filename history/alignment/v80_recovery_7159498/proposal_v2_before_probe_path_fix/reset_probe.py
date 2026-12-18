"""Reconstruct the blocked current observation; execute zero policy actions."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys

import numpy as np
import torch

from v33.common import ROOT,SHARED,allocation,now,write

BASE=ROOT/'alignment/v80_recovery_7159498'
ASSETS=SHARED/'assets/cosmos_visual_alignment/v80_recovery_7159498'
CASE='plus_t05_c0_v0_i07'
def ah(x):return hashlib.sha256(np.asarray(x).tobytes()).hexdigest()

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--require-match',action='store_true');parser.add_argument('--case-id',default=CASE);args=parser.parse_args()
    allocation();torch.set_num_threads(8)
    plan=json.loads((ROOT/'alignment/v80_native7500_evaluation/evaluation_plan.json').read_text())
    case=next(c for c in plan['cases'] if c['case_id']==args.case_id);spec=case['spec']
    recovery=json.loads((BASE/'recovery_plan.json').read_text())
    selected=recovery['case_probes'][args.case_id]
    if args.require_match:assert os.environ.get('SLURMD_NODENAME')==selected['recovery_node']
    expected=json.loads(Path(case['canonical_start_reference']).read_text())
    out=ASSETS/'reset_probes'/os.environ['SLURM_JOB_ID'];assert not out.exists();out.mkdir(parents=True)
    from v34 import safe_storage
    safe_storage.BASE=BASE;safe_storage.storage_check(10_000_000)
    from simulator_logging import prepare_simulator_logging
    prepare_simulator_logging(out/'logging')
    from bind_egl_cuda import bind_egl_to_current_cuda
    binding=bind_egl_to_current_cuda(out/'binding')
    package=ROOT/'alignment/vendor/LIBERO-plus'
    sys.path.insert(0,str(package));os.environ['LIBERO_CONFIG_PATH']=str(ROOT/'alignment/configs/libero_plus')
    from libero.libero.envs import OffScreenRenderEnv
    import libero.libero.envs.env_wrapper as wrapper
    from robosuite.utils.transform_utils import quat2axisangle
    assert 'alignment/vendor/LIBERO-plus' in str(Path(wrapper.__file__).resolve())
    source=package/'libero/libero'
    bddl=source/'bddl_files/libero_10'/(spec['name']+'.bddl')
    # The official wrapper strips view/init/noise suffixes before opening its
    # BDDL. Match the frozen native instruction lookup exactly as well.
    language_bddl=source/'bddl_files/libero_10'/(spec['name'].split('_view_')[0]+'.bddl')
    instruction=re.search(r'\(:language\s+(.*?)\)',language_bddl.read_text()).group(1)
    states=torch.load(source/'init_files/libero_10'/(spec['base_task_name']+'.pruned_init'),map_location='cpu',weights_only=False)
    records=[]
    for repeat in range(2):
        np.random.seed(7);torch.manual_seed(7);torch.cuda.manual_seed_all(7)
        env=OffScreenRenderEnv(bddl_file_name=str(bddl),camera_heights=256,camera_widths=256)
        try:
            env.seed(7);env.reset();raw=states[spec['init_state_id']]
            assert ah(np.asarray(raw,dtype=np.float64))==selected['raw_initial_state_sha256']
            obs=env.set_init_state(raw)
            for _ in range(10):obs,_,_,_=env.step([0,0,0,0,0,0,-1])
            image=np.ascontiguousarray(obs['agentview_image'][::-1,::-1]);wrist=np.ascontiguousarray(obs['robot0_eye_in_hand_image'][::-1,::-1])
            proprio=np.concatenate([obs['robot0_eef_pos'],quat2axisangle(obs['robot0_eef_quat']),obs['robot0_gripper_qpos']]).astype(np.float32)
            sim=np.asarray(env.sim.get_state().flatten())
            actual=dict(image_sha256=ah(image),wrist_sha256=ah(wrist),proprio_sha256=ah(proprio),instruction=instruction,post_warmup_simulator_state_sha256=ah(sim))
            filename=out/f'current_repeat{repeat}.npz'
            np.savez_compressed(filename,image=image,wrist_image=wrist,proprio=proprio,simulator_state=sim,instruction=np.array(instruction))
            fields={k:actual[k]==expected[k] for k in expected}
            record=dict(repeat=repeat,case_id=args.case_id,actual=actual,expected=expected,field_exact=fields,passed=all(fields.values()),current_observation=str(filename),raw_initial_state_sha256=ah(np.asarray(raw,dtype=np.float64)),fixed_noop_warmup_steps=10,policy_actions=0)
            try:
                from OpenGL.GL import glGetString,GL_VENDOR,GL_RENDERER,GL_VERSION
                record['OpenGL']={k:(glGetString(v) or b'').decode(errors='replace') for k,v in [('vendor',GL_VENDOR),('renderer',GL_RENDERER),('version',GL_VERSION)]}
            except Exception as e:record['OpenGL_query_unavailable']=str(e)
            records.append(record);write(out/'progress.json',dict(status='running',records=records,new_rollouts=0,new_training_updates=0));print(json.dumps(record),flush=True)
        finally:env.close()
    result=dict(status='completed_reset_diagnostic_only',utc=now(),GPU_job=os.environ['SLURM_JOB_ID'],node=os.environ.get('SLURMD_NODENAME'),case_id=args.case_id,records=records,binding=binding,all_exact=all(r['passed'] for r in records),new_policy_actions=0,new_rollouts=0,new_training_updates=0,require_match=args.require_match)
    write(out/'completed.json',result);write(BASE/f'probe_{os.environ["SLURM_JOB_ID"]}.json',dict(completed=str(out/'completed.json'),all_exact=result['all_exact'],node=result['node']))
    if args.require_match:assert result['all_exact'],'Strict first-observation probe failed; do not load/evaluate the policy'

if __name__=='__main__':main()
