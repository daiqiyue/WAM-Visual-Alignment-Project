"""Retry five infrastructure cases; preserve original seven and two v2 passes."""
from argparse import ArgumentParser
from pathlib import Path
import json
import os
import subprocess
import sys
import traceback
import numpy as np
from v33.common import ROOT,SHARED,digest,now,sha,write

BASE=Path(__file__).resolve().parent/'attempt3'
BASE.mkdir(exist_ok=True)
VENDOR=ROOT/'alignment/vendor/LIBERO-plus/libero/libero'
ASSETS=SHARED/'assets/cosmos_visual_alignment/evaluation_scope_20261115/seven_category_smoke_v3'


def plan():
    value=json.loads((BASE.parent/'environment_smoke_plan_v3.json').read_text())
    assert value['identity_sha256']==digest({k:v for k,v in value.items() if k!='identity_sha256'})
    for name,expected in value['sources'].items():assert sha(ROOT/name)==expected,name
    return value


def child(index):
    identity=plan();case=identity['cases'][index]
    out=BASE/'environment_smoke'/f'case{index}';out.mkdir(parents=True,exist_ok=True)
    assert not (out/'result.json').exists(),'Preserve any previous attempt'
    image_dir=ASSETS/f'case{index}';image_dir.mkdir(parents=True,exist_ok=False)
    result=dict(status='running',case=case,job=os.environ['SLURM_JOB_ID'],policy_loaded=False,teacher_loaded=False,
        new_policy_rollouts=0,noops=10,policy_success=None,scope='environment compatibility only, not control evaluation')
    env=None
    try:
        import torch
        torch.set_num_threads(4)
        assert torch.cuda.is_available() and torch.cuda.device_count()==1 and os.environ.get('SLURM_JOB_ID')
        sys.path.insert(0,str(ROOT/'alignment/vendor/LIBERO-plus'))
        from bind_egl_cuda import bind_egl_to_current_cuda
        binding=bind_egl_to_current_cuda(out/'binding');result['GPU_binding']=binding
        from libero.libero.envs import OffScreenRenderEnv
        import libero.libero.envs.env_wrapper as wrapper
        assert Path(wrapper.__file__).resolve()==VENDOR/'envs/env_wrapper.py'
        from robosuite.utils.transform_utils import quat2axisangle
        from PIL import Image
        np.random.seed(7);torch.manual_seed(7);torch.cuda.manual_seed_all(7)
        assert sha(case['bddl'])==case['bddl_sha256'] and sha(case['official_initial_states'])==case['init_sha256']
        # The official wrapper resolves the virtual view/initstate/noise filename.
        virtual=VENDOR/'bddl_files/libero_10'/(case['name']+'.bddl')
        env=OffScreenRenderEnv(bddl_file_name=str(virtual),camera_heights=256,camera_widths=256)
        env.seed(7);env.reset()
        states=torch.load(case['official_initial_states'],map_location='cpu',weights_only=False)
        states=np.asarray(states)
        if case['official_reshape_one_state']:states=states.reshape(1,-1)
        assert states.ndim==2 and len(states)>0 and np.isfinite(states).all()
        initial=states[0];dimension=env.sim.get_state().flatten().size
        result.update(available_init_rows=len(states),provided_state_dimension=initial.size,simulator_state_dimension=dimension)
        assert initial.size==dimension,'Official state/model flattened dimensions disagree'
        obs=env.set_init_state(initial)
        np.save(image_dir/'provided_initial_state.npy',initial)
        models=[robot.robot_model.__class__.__name__ for robot in env.robots];result['actual_robot_models']=models
        if case['category']=='Robot Initial States':
            expected=int(case['name'].split('_initstate_')[1].split('_')[0])
            result['expected_robot_configuration']=expected
            assert expected>0 and any(name=='OnTheGroundPanda'+str(expected) for name in models),models
        language=env.language_instruction
        if isinstance(language,(list,tuple)):language=' '.join(language)
        result['actual_language']=language
        assert ' '.join(str(language).casefold().split())==' '.join(case['bddl_language'].casefold().split()),'BDDL language differs from actual environment'

        def capture(observation,tag):
            values=[np.ascontiguousarray(observation[key][::-1,::-1]) for key in ['agentview_image','robot0_eye_in_hand_image']]
            assert all(v.shape==(256,256,3) and v.dtype==np.uint8 for v in values)
            Image.fromarray(np.concatenate(values,axis=1)).save(image_dir/(tag+'.png'))
            return {name:dict(shape=list(v.shape),sha256=__import__('hashlib').sha256(v.tobytes()).hexdigest()) for name,v in zip(['external','wrist'],values)}
        result['after_state_set']=capture(obs,'after_state_set')
        for _ in range(10):obs,_,_,_=env.step([0,0,0,0,0,0,-1])
        result['after10noops']=capture(obs,'after10noops')
        proprio=np.concatenate([obs['robot0_eef_pos'],quat2axisangle(obs['robot0_eef_quat']),obs['robot0_gripper_qpos']])
        assert proprio.shape==(8,) and np.isfinite(proprio).all()
        result.update(proprio_dimension=8,image_assets=str(image_dir),noise_code=getattr(env,'noise',None),
            initial_goal_state=bool(env.check_success()),status='environment_passed_not_policy_success')
        np.save(image_dir/'post_noop_state.npy',env.sim.get_state().flatten())
    except Exception:
        result.update(status='environment_failed_not_policy_failure',error=traceback.format_exc())
    finally:
        if env is not None:
            try:env.close()
            except Exception:result.update(status='environment_failed_not_policy_failure',close_error=traceback.format_exc())
        result['utc']=now();write(out/'result.json',result)
    return 0 if result['status']=='environment_passed_not_policy_success' else 1


def parent():
    identity=plan()
    from v34 import safe_storage
    safe_storage.BASE=BASE;safe_storage.storage_check(10_000_000)
    assert not ASSETS.exists() and not (BASE/'environment_smoke').exists()
    ASSETS.mkdir(parents=True);(BASE/'environment_smoke').mkdir()
    statuses=[]
    for i,case in enumerate(identity['cases']):
        cmd=[str(ROOT/'phase1/envs/models/bin/python'),'-u',str(Path(__file__).resolve()),'--case-index',str(i)]
        path=BASE/'environment_smoke'/f'case{i}';path.mkdir()
        with (path/'child.log').open('w') as log:
            try:
                r=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,timeout=180)
                receipt=dict(returncode=r.returncode,timeout=False)
            except subprocess.TimeoutExpired:
                receipt=dict(returncode=None,timeout=True)
        output=path/'result.json'
        result=json.loads(output.read_text()) if output.exists() else dict(status='infrastructure_timeout_or_exit_no_result',policy_success=None)
        statuses.append(dict(category=case['category'],name=case['name'],official_id=case['official_id'],receipt=receipt,result=result))
        write(BASE/'environment_smoke_status.json',dict(status='running',utc=now(),results=statuses,new_policy_rollouts=0))
    passed=sum(r['result']['status']=='environment_passed_not_policy_success' and r['receipt']['returncode']==0 for r in statuses)
    write(BASE/'environment_smoke_status.json',dict(status='completed_environment_checks' if passed==len(identity['cases']) else 'completed_with_environment_errors',
        utc=now(),GPU_job=os.environ['SLURM_JOB_ID'],plan_sha256=identity['identity_sha256'],passed=passed,attempted=len(identity['cases']),
        results=statuses,policy_loaded=False,new_policy_rollouts=0,benchmark_success_rate=None,
        full_Long_ready=False,exposure='These7attemptedvariants aredevelopmentinfrastructurecases, notunseenfinal',
        interpretation='One representative per category only; no policy or teacher loaded, no robustness or fullsuite readiness claim.'))


def main():
    parser=ArgumentParser();parser.add_argument('--case-index',type=int);args=parser.parse_args()
    if args.case_index is None:parent()
    else:sys.exit(child(args.case_index))


if __name__=='__main__':main()
