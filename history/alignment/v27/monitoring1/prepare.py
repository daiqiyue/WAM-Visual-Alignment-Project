import ast
import json
import os
from datetime import datetime,timezone
from .common import HERE,ROOT,training_gate,sha,digest


def main():
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['SLURM_JOB_ID']
    training,_=training_gate();sources=dict(training['sources'])
    for p in list(HERE.glob('*.py'))+list(HERE.glob('*.sbatch'))+[ROOT/'alignment/v26/analysis/curves.py']:
        if p.suffix=='.py':ast.parse(p.read_text(),filename=str(p))
        sources[str(p.relative_to(ROOT))]=sha(p)
    plan=dict(state='locked_partial_measured_milestones_not_control_selection',CPU_preflight_job=os.environ['SLURM_JOB_ID'],
        created_UTC=datetime.now(timezone.utc).isoformat(),training_plan_sha256=training['identity_sha256'],
        milestones=training['validation_steps']['full'][:-1],fixed_final_endpoint=5000,
        exact_input_prefix_audit=True,original_raw_validation_points=True,training_log_prefix_snapshots=True,
        clipping_statistics='native returned global gradient norms and coefficient formula, not AdamW effective LR',
        no_new_GPU_jobs=True,new_measurements=False,formal_or_reserved=False,goal_achieved=False,sources=sources)
    plan['identity_sha256']=digest(plan)
    with (HERE/'evidence/plan.json').open('x') as f:json.dump(plan,f,indent=2)
    print({k:v for k,v in plan.items() if k!='sources'},flush=True)


if __name__=='__main__':main()
