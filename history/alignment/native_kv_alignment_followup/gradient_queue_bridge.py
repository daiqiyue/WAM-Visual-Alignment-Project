"""Move one existing read-only diagnostic request when COE permits it.

No submission, cancellation, hold release, priority boost or model operation.
Other project jobs and the fixed simulator dispatcher are never changed.
"""

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import subprocess
from time import monotonic, sleep

from .common import BASE, ROOT, digest, done, read, sha, write
from .evaluation_queue_bridge import inspect

OUT = BASE/'gradient_diagnosis/queue_bridge'
SCRIPT = BASE/'GRADIENT_DIAG_GPU.sbatch'


def eligible(fields, job):
    return bool(fields and fields.get('JobId') == str(job) and fields.get('Account') == 'ece'
                and re.search(r'\('+str(os.getuid())+r'\)$', fields.get('UserId', ''))
                and fields.get('Command') == str(SCRIPT)
                and fields.get('JobState') == 'PENDING' and fields.get('Priority') != '0'
                and fields.get('Reason') not in ('JobHeldUser', 'JobHeldAdmin')
                and (fields.get('Partition'), fields.get('QOS')) == ('ice-gpu', 'coc-ice'))


def main():
    assert os.environ['SLURM_JOB_ID'].isdecimal() and not os.environ.get('CUDA_VISIBLE_DEVICES')
    p = read(BASE/'gradient_diagnosis/plan.json')
    assert p['identity_sha256'] == digest({k:v for k,v in p.items() if k != 'identity_sha256'})
    done(p['cpu_job'])
    assert p['no_optimizer_step'] and not p['new_training_or_evaluation']
    assert sha(SCRIPT) == p['sources'][str(SCRIPT.relative_to(ROOT))]
    submission = read(BASE/'gradient_diagnosis/submission.json')
    assert submission['plan'] == p['identity_sha256']
    job = submission['GPU_job']; assert job.isdecimal()
    fixture = dict(JobId=job, Account='ece', UserId='own('+str(os.getuid())+')', Command=str(SCRIPT),
                   JobState='PENDING', Priority='1', Reason='Priority', Partition='ice-gpu', QOS='coc-ice')
    assert eligible(fixture, job)
    for change in ({'Command':'/tmp/unrelated.sbatch'}, {'Account':'unrelated'}, {'UserId':'other(1)'},
                   {'JobState':'RUNNING'}, {'Reason':'JobHeldUser'}, {'Priority':'0'}):
        assert not eligible(dict(fixture, **change), job)
    assert not eligible(inspect('7238640'), '7238640')
    assert not eligible(inspect('7241684'), '7241684')
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT/'source_at_execution.py').open('x') as stream:
        stream.write(Path(__file__).read_text())
    write(OUT/'admission.json', dict(cpu_job=os.environ['SLURM_JOB_ID'], target_job=job,
          plan=p['identity_sha256'], scope='Only this existing read-only pending diagnostic request',
          held_running_unrelated_guards_passed=True, source_sha256=sha(Path(__file__)),
          creates_GPU_jobs=False, may_cancel_release_or_boost_priority=False))
    started = monotonic()
    while monotonic()-started < 11.5*3600:
        f = inspect(job)
        if f and (f.get('JobState') != 'PENDING' or
                  (f.get('Partition'), f.get('QOS')) == ('coe-gpu', 'coe-ice')):
            write(OUT/'status.json', dict(status='request_migrated_or_no_longer_pending_no_compute_completion_claim',
                  job=job, observed=f, new_GPU_jobs=0))
            return
        if eligible(f, job):
            result = subprocess.run(['scontrol', 'update', 'JobId='+job,
                                     'Partition=coe-gpu', 'QOS=coe-ice'], text=True, capture_output=True)
            event = dict(utc=datetime.now(timezone.utc).isoformat(), job=job, before=f,
                         requested=['Partition=coe-gpu', 'QOS=coe-ice'], returncode=result.returncode,
                         stderr=result.stderr, after=inspect(job))
            with (OUT/'events.jsonl').open('a') as stream:
                stream.write(json.dumps(event)+'\n')
        write(OUT/'status.json', dict(status='watching_only_own_readonly_pending_request', job=job,
              cpu_job=os.environ['SLURM_JOB_ID'], utc=datetime.now(timezone.utc).isoformat(), new_GPU_jobs=0))
        sleep(30)
    write(OUT/'status.json', dict(status='observation_window_ended_not_terminal_claim', job=job, new_GPU_jobs=0))


if __name__ == '__main__':
    main()
