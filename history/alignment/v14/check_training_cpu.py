"""Source/case/resource negative checks only; not a GPU correctness result."""
import ast
import json
import os
from pathlib import Path
from .prepare_training import BASE,MODES,sha
from .launch_training import load_plan


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    plan=load_plan();assert plan['modes']==list(MODES) and plan['LR']==1e-5
    assert plan['alignment_weights']=={MODES[0]:0.,MODES[1]:0.,MODES[2]:.1}
    assert plan['user_GPU_hour_cap'] is None and plan['original_episode_split']==[308,71]
    assert len(plan['evaluation_cases'])==40 and plan['new_policy_rollouts_planned']==120
    for name in ['data.py','objective.py','driver.py','launch_training.py','admit_training.py','submit_training.py']:
        ast.parse((BASE/name).read_text(),filename=name)
    os.environ.pop('SLURM_JOB_ID',None)
    from v8.continue_budgeted import check_allocation
    rejected=False
    try:check_allocation(plan,'smoke')
    except AssertionError as error:rejected='allocated Slurm job' in str(error)
    assert rejected
    path=BASE/'training_jobs/CPU_preflight.json';assert not path.exists()
    report=dict(status='passed_CPU_source_contracts_not_GPU_training',training_plan_sha256=plan['identity_sha256'],sources=len(plan['sources']),
                baseline_auxiliary_weights_exact=True,existing_LR_and_architecture_retained=True,unallocated_GPU_work_rejected_before_Torch=True,
                fixed_existing_development_cases=40,user_GPU_hour_cap=None,image_cache_status='pending_actual_GPU_cache_and_CPU_audit',
                actual_new_training_updates=0,actual_new_policy_rollouts=0,source_sha256=sha(__file__))
    path.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))


if __name__=='__main__':main()
