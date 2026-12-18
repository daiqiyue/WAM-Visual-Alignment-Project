import ast
from datetime import datetime,timezone
import json
import os
import subprocess
from .common import HERE, EV, ROOT, BASE, read, sha, digest, original_gate, admitted_model


def main():
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['SLURM_JOB_ID']
    original=original_gate();model=admitted_model()
    failure=ROOT/'alignment/v29/analysis/jobs/curves-6954771.log'
    assert "KeyError: 'samples'" in failure.read_text()
    sources=dict(original['sources'])
    paths=list(HERE.glob('*.py'))+list(HERE.glob('*.sbatch'))
    paths += [failure,BASE/'evidence/full_admission.json']
    for path in paths:
        if path.suffix=='.py':ast.parse(path.read_text())
        if path.suffix=='.sbatch':subprocess.run(['bash','-n',str(path)],check=True)
        sources[str(path.relative_to(ROOT))]=sha(path)
    proof=dict(state='original_CPU_plot_failed_without_affecting_training_or_eval',CPU_job='6954771',
        error="KeyError: samples",original_source_sha256=sha(HERE.parent/'curves.py'),log_sha256=sha(failure),
        allocated_CPU_seconds=38,scope='Reporting only; original JSONL has aggregates and standalone per-step JSON has samples',
        original_code_and_results_unchanged=True,checkpoint_sha256=model['sha256'],
        new_GPU_jobs=0,new_policy_rollouts=0)
    with (EV/'preserved_failure.json').open('x') as f:json.dump(proof,f,indent=2)
    plan=dict(original,state='locked_reporting_only_schema_repair_R1',CPU_job=os.environ['SLURM_JOB_ID'],
        created_UTC=datetime.now(timezone.utc).isoformat(),parent_reporting_contract_sha256=original['identity_sha256'],
        checkpoint_sha256=model['sha256'],repair='Identity checks use samples in per-step JSON; verify every curve aggregate against that same file; no metric edits or new model forward',
        new_GPU_jobs=0,new_rollouts=0,original_failed_CPU='6954771',sources=sources)
    plan.pop('identity_sha256');plan['identity_sha256']=digest(plan)
    with (EV/'source_plan.json').open('x') as f:json.dump(plan,f,indent=2)
    print({k:v for k,v in plan.items() if k!='sources'},flush=True)


if __name__=='__main__':main()
