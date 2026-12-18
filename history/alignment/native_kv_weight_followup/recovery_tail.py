"""Keep accepted jobs; retry only missing CPU submissions after real completion.

This infrastructure recovery is outside the frozen scientific source set.
It never creates another qualification/training GPU job, changes a model,
edits a running job, releases a hold, or rescores a failed policy rollout.
"""

from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
from time import monotonic, sleep

from .common import BASE, ROOT, checked, read, sha, write

OUT = BASE/'submission_recovery'
LIVE = {'PENDING','RUNNING','COMPLETING','REQUEUED','REQUEUE_FED','REQUEUE_HOLD','CONFIGURING'}


def accounting(job):
    raw = subprocess.check_output(['sacct','-X','-n','-P','-j',str(job),
                                   '-o','JobIDRaw,State,ExitCode'],text=True).strip()
    fields = raw.split('|')
    assert len(fields) == 3 and fields[0] == str(job), raw
    return fields[1].split()[0],fields[2]


def inspect(job):
    result = subprocess.run(['scontrol','show','job',str(job),'-o'],text=True,capture_output=True)
    if result.returncode:
        return None
    return dict(x.split('=',1) for x in result.stdout.split() if '=' in x)


def allowed(fields,job,script):
    return bool(fields and fields.get('JobId') == str(job) and fields.get('Account') == 'ece'
        and re.search(r'\('+str(os.getuid())+r'\)$',fields.get('UserId',''))
        and fields.get('Command') == str(BASE/script) and fields.get('WorkDir') == str(ROOT)
        and fields.get('JobState') == 'PENDING' and fields.get('Priority') != '0'
        and fields.get('Reason') not in ('JobHeldUser','JobHeldAdmin')
        and (fields.get('Partition'),fields.get('QOS')) == ('ice-gpu','coc-ice'))


def event(value):
    with (OUT/'tail_events.jsonl').open('a') as stream:
        stream.write(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(),**value))+'\n')


def migrate_existing():
    jobs = read(BASE/'submission.json')['jobs']
    pending = [(jobs['qualification'],'GPU.sbatch'),(jobs['training'],'SEGMENT_GPU.sbatch')]
    dispatch = BASE/'development/dispatch.json'
    if dispatch.exists():
        pending += [(j,'EVAL_GPU.sbatch') for j in read(dispatch)['jobs'].values()]
    for job,script in pending:
        before = inspect(job)
        if not allowed(before,job,script):
            continue
        result = subprocess.run(['scontrol','update','JobId='+job,
                                 'Partition=coe-gpu','QOS=coe-ice'],text=True,capture_output=True)
        event(dict(operation='migrate_existing_own_pending_request',job=job,before=before,
                   returncode=result.returncode,stderr=result.stderr,after=inspect(job)))


def submit_missing(key,script,arguments,predecessor):
    assert accounting(predecessor) == ('COMPLETED','0:0')
    ledger = read(BASE/'submission.json')
    assert key not in ledger['jobs']
    # The predecessor has already really completed. Its worker receipts are
    # checked again by the next worker; avoid a stale completed-job dependency.
    for qos in ('coe-ice','coc-ice'):
        args = ['sbatch','--parsable','--partition=ice-cpu','--qos='+qos,
                str(BASE/script),*arguments]
        result = subprocess.run(args,cwd=ROOT,text=True,capture_output=True)
        entry = dict(key=key,args=args,returncode=result.returncode,stdout=result.stdout,
                     stderr=result.stderr,fulfilled_predecessor=predecessor,
                     predecessor_actual_state='COMPLETED0:0',recovery_cpu=os.environ['SLURM_JOB_ID'])
        ledger['events'].append(entry)
        if result.returncode == 0:
            job = result.stdout.strip().split(';')[0]
            assert job.isdecimal()
            ledger['jobs'][key] = job
            write(BASE/'submission.json',ledger)
            event(dict(operation='submit_missing_stage_once',key=key,job=job,predecessor=predecessor))
            return job
        write(BASE/'submission.json',ledger)
        if 'QOSMaxSubmitJobPerUserLimit' not in result.stderr:
            raise RuntimeError(result.stderr)
    event(dict(operation='legal_CPU_submit_slots_temporarily_full',key=key,new_job_created=False))
    return None


def run():
    plan = checked()
    ledger = read(BASE/'submission.json')
    original = read(OUT/'submission.json')['jobs']
    assert all(ledger['jobs'][key] == job for key,job in original.items())
    fixture = dict(JobId='1',Account='ece',UserId='researcher('+str(os.getuid())+')',
           Command=str(BASE/'GPU.sbatch'),WorkDir=str(ROOT),JobState='PENDING',
           Priority='1',Reason='Priority',Partition='ice-gpu',QOS='coc-ice')
    assert allowed(fixture,'1','GPU.sbatch')
    for change in ({'JobState':'RUNNING'},{'Reason':'JobHeldUser'}, {'Priority':'0'},
                   {'Command':'/tmp/another-project.sbatch'},{'UserId':'someone(1)'},
                   {'Account':'other'},{'WorkDir':'/tmp'}):
        assert not allowed(dict(fixture,**change),'1','GPU.sbatch')
    (OUT/'tail_source_at_execution.py').write_bytes(Path(__file__).read_bytes())
    write(OUT/'tail_admission.json',dict(cpu_job=os.environ['SLURM_JOB_ID'],
          plan=plan['identity_sha256'],source_sha256=sha(Path(__file__)),
          retained_original_job_IDs=original,scope_guards_passed=True,
          existing_GPU_jobs_only_no_new_training_submissions=True,
          missing_stages_submitted_only_after_actual_predecessor_completion=True))
    start = monotonic()
    while monotonic()-start < 17.5*3600:
        migrate_existing()
        jobs = read(BASE/'submission.json')['jobs']
        for key,job in jobs.items():
            actual = accounting(job)
            if actual != ('COMPLETED','0:0') and actual[0] not in LIVE:
                write(OUT/'tail_stage_failed.json',dict(stage=key,job=job,
                      actual_state=list(actual),no_policy_outcome_imputed=True,
                      no_replacement_or_rerun_submitted=True))
                raise RuntimeError((key,job,actual))
        for predecessor,key,script,args in (
            ('curves','development_dispatch','EVAL_CPU.sbatch',[]),
            ('development_dispatch','results','REVIEW_CPU.sbatch',['results'])):
            if predecessor not in jobs:
                break
            previous = accounting(jobs[predecessor])
            if previous != ('COMPLETED','0:0'):
                assert previous[0] in LIVE, (predecessor,previous)
                break
            if key not in jobs:
                job = submit_missing(key,script,args,jobs[predecessor])
                if job is None:
                    break
                jobs[key] = job
        if 'results' in jobs:
            last = accounting(jobs['results'])
            if last == ('COMPLETED','0:0'):
                result = read(BASE/'results_review/LATEST.json')
                assert result['cpu_job'] == jobs['results'] and result['status'] == 'completed'
                write(OUT/'tail_completed.json',dict(cpu_job=os.environ['SLURM_JOB_ID'],
                      status='all_original_and_missing_stages_really_completed',jobs=jobs,
                      results_pointer_sha256=sha(BASE/'results_review/LATEST.json')))
                return
            assert last[0] in LIVE, last
        write(OUT/'tail_status.json',dict(cpu_job=os.environ['SLURM_JOB_ID'],
              status='watching_original_chain_and_retrying_only_missing_stages',
              utc=datetime.now(timezone.utc).isoformat(),jobs=jobs,
              new_training_GPU_jobs_by_recovery=0))
        sleep(30)
    write(OUT/'tail_status.json',dict(status='observation_window_ended_not_training_completion'))


if __name__ == '__main__':
    assert os.environ['SLURM_JOB_ID'].isdecimal() and not os.environ.get('CUDA_VISIBLE_DEVICES')
    with (OUT/'tail.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run()
