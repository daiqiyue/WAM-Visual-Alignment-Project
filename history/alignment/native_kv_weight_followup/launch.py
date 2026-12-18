"""Submit one gated continuation, preserving a durable per-submission ledger."""

import os
from pathlib import Path
import subprocess

from .common import BASE, ROOT, done, read, sha, write


def submit(key, script, arguments, dependencies, gpu=False):
    journal = BASE/'submission.json'
    state = read(journal) if journal.exists() else dict(jobs={},events=[])
    assert key not in state['jobs'], ('Refusing duplicate submission',key)
    command = ['sbatch','--parsable','--dependency=afterok:'+':'.join(dependencies)]
    attempts = (['--partition=coe-gpu','--qos=coe-ice'], []) if gpu else ([],)
    for override in attempts:
        args = [*command,*override,str(BASE/script),*arguments]
        result = subprocess.run(args,cwd=ROOT,text=True,capture_output=True)
        state['events'].append(dict(key=key,args=args,returncode=result.returncode,
                                    stdout=result.stdout,stderr=result.stderr))
        if result.returncode == 0:
            job = result.stdout.strip().split(';')[0]
            assert job.isdecimal()
            state['jobs'][key] = job
            write(journal,state)
            return job
        write(journal,state)
        assert gpu and ('qos' in result.stderr.lower() or 'limit' in result.stderr.lower()), result.stderr
    raise RuntimeError('PACE rejected both authorized GPU queues; see preserved submission.json')


def main():
    assert os.environ['SLURM_JOB_ID'].isdecimal() and not os.environ.get('CUDA_VISIBLE_DEVICES')
    assert not (BASE/'submission.json').exists(), 'Do not resubmit a partial/complete pipeline'
    # Capacity failure prevents submission of every new GPU request.
    from .prepare import admit
    admit()
    admission = read(BASE/'admission.json')
    plan = read(BASE/'execution_plan.json')
    self_job = os.environ['SLURM_JOB_ID']
    assert admission['cpu_job'] == self_job
    qualification = submit('qualification','GPU.sbatch',['qualify'],[self_job],gpu=True)
    qual_audit = submit('qualification_audit','CPU.sbatch',['qualification'],[qualification])
    train = submit('training','SEGMENT_GPU.sbatch',[],[qual_audit],gpu=True)
    final_audit = submit('training_audit','SEGMENT_CPU.sbatch',['final'],[train])
    full_state = submit('state_audit','REVIEW_CPU.sbatch',['state'],[final_audit])
    curves = submit('curves','REVIEW_CPU.sbatch',['curves'],[full_state])
    development = submit('development_dispatch','EVAL_CPU.sbatch',[],[curves])
    report = submit('results','REVIEW_CPU.sbatch',['results'],[development])
    write(BASE/'pipeline_submitted.json',dict(cpu_job=self_job,execution_plan=plan['identity_sha256'],
          parent_evaluation_completed=True,admission_sha256=sha(BASE/'admission.json'),
          status='dependent_jobs_submitted_not_training_completed',
          qualification=qualification,training=train,development_dispatch=development,report=report,
          new_optimizer_updates=0))
    print('SINGLE_WEIGHT_COMPARISON_DEPENDENCIES_SUBMITTED',flush=True)


if __name__=='__main__':
    main()
