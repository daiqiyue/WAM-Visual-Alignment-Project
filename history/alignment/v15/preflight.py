"""CPU-only source-difference, fixed data/case and pre-allocation rejection checks."""
import ast
import difflib
import json
import os
import subprocess
import sys
from .prepare_training import ROOT,BASE,PARENT,PLAN,MODES,sha,read
from .launch_training import load_plan,cache_gate


def main():
    assert os.environ.get('SLURM_JOB_ID') and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    plan=load_plan();cache_gate(plan)
    target=BASE/'evidence/preflight.json';assert not target.exists()
    old=(PARENT/'objective.py').read_text();new=(BASE/'objective.py').read_text()
    expected=old.replace('"""Matched native RGB objectives; only background input and readout loss vary."""',
        '"""v15 missing factorial cell: native photometric pairing plus existing readout loss."""')
    expected=expected.replace("MODES=('native_photometric','native_background_aug','native_background_readout')","MODES=('native_photometric_readout',)")
    expected=expected.replace("runtime.mode=='native_photometric'","runtime.mode==MODES[0]").replace("runtime.mode!='native_photometric'","runtime.mode!=MODES[0]")
    expected=expected.replace("assert weight==(.1 if runtime.mode=='native_background_readout' else 0.)","assert runtime.mode in MODES and weight==.1")
    assert new==expected,'Only mode/source-selection and auxiliary-weight admission differ in objective'
    windows=read(PARENT/'paired_data/plan.json');assert windows['identity_sha256']==plan['window_plan_sha256']
    train=windows['sequence']['train'];validation=windows['sequence']['validation']
    assert len(train)==2000 and len(set(train))==1987 and len(validation)==20
    train_episodes={s.split(':')[0] for s in train};val_episodes={s.split(':')[0] for s in validation}
    assert len(train_episodes)==308 and len(val_episodes)==10 and not train_episodes&val_episodes
    assert plan['original_episode_split']==[308,71]
    assert len(plan['evaluation_cases'])==40 and plan['evaluation_cases']==read(PARENT/'training_plan.json')['evaluation_cases']
    assert all(case['spec']['policy_seed']==7 for case in plan['evaluation_cases'])
    # Even a forged job id must be rejected without importing Torch or creating an output.
    env=dict(os.environ,SLURM_JOB_ID='not_an_allocation')
    test=subprocess.run([sys.executable,'-c',"from v8.continue_budgeted import check_allocation; check_allocation({'GPU_caps_seconds':{'smoke':2700}},'smoke')"],env=env,text=True,capture_output=True,timeout=20)
    assert test.returncode!=0 and 'GPU work requires an allocated Slurm job' in test.stderr
    assert 'torch' not in sys.modules
    for name in plan['sources']:
        if name.endswith('.py'):ast.parse((ROOT/name).read_text(),filename=name)
    (BASE/'evidence/objective_diff.patch').write_text(''.join(difflib.unified_diff(old.splitlines(True),new.splitlines(True),fromfile='frozen v14 objective',tofile='v15 missing-cell objective')))
    result=dict(passed=True,CPU_job=os.environ['SLURM_JOB_ID'],plan_sha256=plan['identity_sha256'],
        source_files=len(plan['sources']),same_objective_math_except_scoped_mode_and_weight=True,
        exact_parent_cache_and_fixed40_cases=True,train_validation_episode_disjoint=True,
        no_allocation_rejected_before_Torch=True,independent_C0_required=True,
        GPU_checks='not run; initial validation and first C0 losses, gradients, exact recovery and native sampler required in smoke',
        user_GPU_hour_cap=None)
    target.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':main()
