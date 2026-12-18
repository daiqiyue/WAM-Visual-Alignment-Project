"""Attach the conditional decision to the actual future3x strict report job."""
import json
import os
import subprocess
from pathlib import Path
from ..common import HERE, ROOT, gate, read, sha, completed


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '' and os.environ.get('SLURM_JOB_ID')
    plan, old = gate()
    proof = read(HERE/'evidence/smoke_admission.json')
    assert proof['passed'] and proof['plan_sha256'] == plan['identity_sha256']
    completed(proof['CPU_job'])
    jobs = read(ROOT/'alignment/v25/strength3x/evaluation/evidence/jobs.json')
    assert jobs['state'] == 'submitted40_not_completed'
    report = jobs['jobs']['CPU_report']
    contract = read(HERE/'evidence/decision_revision1_source_contract.json')
    for name, expected in contract['sources'].items():
        assert sha(ROOT/name) == expected, name
    record = dict(state='claiming_conditional_decision', CPU_arm=os.environ['SLURM_JOB_ID'],
        waits_for_actual3x_CPU_report=report, plan_sha256=plan['identity_sha256'],
        own_GPU_qualification_admitted=True, GPU_full_submitted=False)
    path = HERE/'evidence/decision_submission.json'
    with path.open('x') as stream:
        json.dump(record, stream, indent=2)
    job = subprocess.check_output(['sbatch', '--parsable', '--dependency=afterok:'+report,
        str(Path(__file__).resolve().parent/'decision.sbatch')], text=True).strip().split(';')[0]
    assert job.isdigit()
    record.update(state='conditional_CPU_decision_dependency_queued_not_GPU_training', CPU_decision=job)
    path.write_text(json.dumps(record, indent=2)+'\n')
    print(json.dumps(record, indent=2))


if __name__ == '__main__':
    main()
