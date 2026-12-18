"""CPU synthetic arithmetic checks, no actual new control outcomes consulted."""
import json
import os
from .prepare import HERE,load_plan
from .stats import check_math

def main():
    assert os.environ.get('SLURM_JOB_ID') and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    plan=load_plan();checks=check_math();p=HERE/'CPU_preflight.json';assert not p.exists()
    value=dict(passed=True,CPU_job=os.environ['SLURM_JOB_ID'],plan_sha256=plan['identity_sha256'],checks=checks,actual_new_policy_outcomes_used=0,new_GPU_jobs=0)
    p.write_text(json.dumps(value,indent=2)+'\n');print(json.dumps(value,indent=2))
if __name__=='__main__':main()
