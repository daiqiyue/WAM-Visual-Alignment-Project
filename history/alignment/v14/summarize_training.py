"""Report completed fixed2000 policies without selecting a favorable model."""
import datetime
import json
import os
from pathlib import Path
from .prepare_training import BASE,MODES


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    target=BASE/'training_summary.json';assert not target.exists()
    plan=json.loads((BASE/'training_plan.json').read_text());rows=[];missing=[]
    for mode in MODES:
        path=BASE/f'full_{mode}_admission.json'
        if not path.exists():missing.append(mode);continue
        admission=json.loads(path.read_text());assert admission['passed'] and admission['plan_sha256']==plan['identity_sha256']
        rows.extend(admission['models'])
    complete=len(rows)==3 and not missing
    smoke=json.loads((BASE/'smoke_admission.json').read_text())
    unique_jobs={r['job_id']:r['allocated_GPU_seconds'] for r in smoke['models']+rows}
    result=dict(status='completed_all_three_fixed2000_training' if complete else 'incomplete_three_arm_training',
                checked_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),CPU_job=os.environ['SLURM_JOB_ID'],plan_sha256=plan['identity_sha256'],
                models=rows,missing_methods=missing,actual_unique_training_GPU_seconds=sum(unique_jobs.values()),
                cost_scope='smoke and policy training only; image generation and control evaluation separate',
                common_data='308train/71original validation; fixed20-window10episode validation subset',
                new_policy_rollouts=0,robustness_conclusion='Unavailable until actual fixed development rollouts complete',user_GPU_hour_cap=None)
    target.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k!='models'},indent=2))
    if not complete:raise SystemExit(2)


if __name__=='__main__':main()
