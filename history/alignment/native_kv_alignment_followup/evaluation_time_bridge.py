"""Apply the already admitted time request independently of QOS migration.

The original queue bridge's combined update can fail entirely when COE is at
its submit cap. This helper only reduces pending requests to the original
40-minute limit. It never submits/cancels jobs or writes evaluation results.
"""

from datetime import datetime, timezone
import os
from pathlib import Path
import subprocess
from time import monotonic, sleep

from .common import BASE, ROOT, digest, done, read, sha, write
from .evaluation_queue_bridge import allowed, duration, inspect


OUT = BASE/'evaluation_time_bridge'


def main():
    assert os.environ['SLURM_JOB_ID'].isdecimal() and not os.environ.get('CUDA_VISIBLE_DEVICES')
    original = read(BASE/'evaluation_queue_bridge/plan.json')
    assert original['identity_sha256'] == digest({k: v for k, v in original.items() if k != 'identity_sha256'})
    done(original['cpu_job'])
    for name, value in original['source_sha256'].items():
        assert sha(ROOT/name) == value, name
    verified = read(BASE/'training_verified.json')
    done(verified['audit_job'])
    assert verified['completed'] and verified['plan'] == original['original_training_plan']
    assert sha(BASE/'development_contract.json') == original['immutable_case_contract_sha256']
    limit = original['evaluation_pending_wall_limit_seconds']
    assert limit == 2400
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT/'source_at_execution.py').open('x') as stream:
        stream.write(Path(__file__).read_text())
    write(OUT/'admission.json', dict(cpu_job=os.environ['SLURM_JOB_ID'],
          original_preadmitted_limit_seconds=limit, original_plan=original['identity_sha256'],
          source_sha256=sha(Path(__file__)), no_case_or_policy_changes=True,
          scope='Pending request time only; preserve QOS migration as a separate operation.'))
    started = monotonic()
    while monotonic()-started < 11.5*3600:
        summary = BASE/'development/summary.json'
        if summary.exists():
            assert read(summary)['new_scored_rollouts'] == 140
            write(OUT/'status.json', dict(status='completed_fixed140_summary_present',
                  cpu_job=os.environ['SLURM_JOB_ID'], new_rollouts=0))
            return
        dispatch = BASE/'development/dispatch.json'
        if dispatch.exists():
            for shard, job in read(dispatch)['jobs'].items():
                assert str(shard) in {str(i) for i in range(7)}
                fields = inspect(job)
                if not allowed(fields, job) or duration(fields['TimeLimit']) <= limit:
                    continue
                updates = ['TimeLimit=00:40:00']
                if fields.get('TimeMin') not in (None, 'N/A') and duration(fields['TimeMin']) > limit:
                    updates.append('TimeMin=00:40:00')
                result = subprocess.run(['scontrol', 'update', 'JobId='+str(job), *updates],
                                        text=True, capture_output=True)
                event = dict(utc=datetime.now(timezone.utc).isoformat(), job=job, shard=int(shard),
                             before=fields, requested=updates, returncode=result.returncode,
                             stderr=result.stderr, after=inspect(job))
                with (OUT/'events.jsonl').open('a') as stream:
                    import json
                    stream.write(json.dumps(event)+'\n')
                print('OWN_PENDING_TIME_ONLY_UPDATE', job, result.returncode, flush=True)
        write(OUT/'status.json', dict(status='watching_only_own_pending_time_requests',
              cpu_job=os.environ['SLURM_JOB_ID'], utc=datetime.now(timezone.utc).isoformat(),
              fixed_cases=140, new_gpu_jobs=0, new_rollouts=0))
        sleep(30)
    write(OUT/'status.json', dict(status='observation_window_ended', new_rollouts=0))


if __name__ == '__main__':
    main()
