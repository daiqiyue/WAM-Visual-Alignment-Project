"""Continue one previously admitted wrist fit after an orderly resource yield."""
from argparse import ArgumentParser
import fcntl
import json
import math
import os
from pathlib import Path
import time

from v33.common import now, sha, write
from v107_action_key_main.common import assert_training_allowed
from v110_key_selected_evaluation.dispatch_ood import observe, submit

from .production import BASE, checked_plan, read


LIVE = {'PENDING', 'CONFIGURING', 'RUNNING', 'COMPLETING', 'RESIZING', 'not_yet_visible'}


def verify_completed(plan, job):
    proof = read(BASE / 'training_completed.json')
    result_path = Path(proof['result_path'])
    assert result_path == BASE / f'RUN_{job}/completed.json'
    assert sha(result_path) == proof['result_sha256']
    result = proof['result']
    assert result == read(result_path)
    assert result['GPU_job'] == job and result['plan_sha256'] == plan['identity_sha256']
    assert result['status'] == 'finished_wrist_20000_GPU_pending_CPU'
    assert result['updates'] == plan['updates'] == 20_000
    return proof['result_sha256']


def continuation(plan, first_job):
    out = BASE / f'RUN_{first_job}'
    path = out / 'resource_yield.json'
    record = read(path)
    assert record['status'] == 'resource_yielded_full_resume_not_completed'
    assert record['GPU_job'] == first_job and record['plan_sha256'] == plan['identity_sha256']
    assert record['run_dirs'] == [str(out)] and record['new_rollouts'] == 0
    saved = record['resume_checkpoint']
    step = record['step']
    assert saved['step'] == step and 0 < step < plan['updates']
    assert saved['role'] == 'resource_resume_only'
    assert saved['parameters_optimizer_RNG_exact'] and saved['physical_actions_exact']
    cp = saved['receipt']
    assert cp['exact_training_resume_available'] and not cp['tensor_or_optimizer_precision_changed']
    assert Path(cp['path']).stat().st_size == cp['bytes'] <= plan['checkpoint_limit_bytes']
    assert sha(cp['path']) == cp['sha256']

    with (out / 'updates.jsonl').open() as stream:
        updates = [json.loads(line) for line in stream]
    assert [row['step'] for row in updates] == list(range(1, step + 1))
    timings = sorted(row['seconds'] for row in updates[-1000:])
    assert all(math.isfinite(value) and value > 0 for value in timings)
    p95_s = timings[math.ceil(0.95 * len(timings)) - 1]
    remaining = plan['updates'] - step
    # Include margin for staging, repeated validation and checkpoint verification.
    requested_hours = max(5, math.ceil((1.3 * p95_s * remaining + 3600) / 3600))
    assert requested_hours <= 16, 'Requested continuation exceeds the verified coe-gpu partition wall time'
    return path, dict(yield_step=step, remaining_updates=remaining, last_updates_p95_seconds=p95_s,
                      requested_hours=requested_hours, resume_record_sha256=sha(path), checkpoint_sha256=cp['sha256'])


def main(first_job):
    assert first_job.isdecimal() and not os.environ.get('CUDA_VISIBLE_DEVICES')
    assert_training_allowed()
    plan = checked_plan()
    assert read(BASE / 'production_jobs.json')['training_GPU'] == first_job
    assert observe(first_job) == ('COMPLETED', '0:0')
    report_path = BASE / 'continuation_progress.json'
    end = time.monotonic() + 55_000
    report = dict(CPU_job=os.environ['SLURM_JOB_ID'], first_GPU=first_job, planned_updates=plan['updates'],
                  plan_sha256=plan['identity_sha256'], queue_limit_retries=0)

    def commit(status, **fields):
        report.update(fields, status=status, utc=now())
        write(report_path, report)

    with (BASE / 'continuation.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert not report_path.exists(), 'Inspect prior submission and live Slurm state before recovering'
        if (BASE / 'training_completed.json').is_file():
            commit('first_allocation_finished_all_updates', proof_sha256=verify_completed(plan, first_job))
            return
        path, inputs = continuation(plan, first_job)
        commit('exact_resource_resume_verified', **inputs)
        args = [f"--time={inputs['requested_hours']:02d}:00:00", str(BASE / 'TRAIN_GPU.sbatch'),
                '--resume', str(path)]
        while time.monotonic() < end:
            job = submit(args)
            if job:
                commit('continuation_submitted', continuation_GPU=job)
                break
            report['queue_limit_retries'] += 1
            commit('waiting_for_gpu_submit_slot')
            time.sleep(30)
        else:
            commit('allocation_ended_before_submission')
            raise SystemExit(1)
        while time.monotonic() < end:
            state, code = observe(job)
            evidence = dict(slurm_state=state, exit_code=code)
            if (state, code) == ('COMPLETED', '0:0'):
                commit('all_updates_finished_verifier_can_start', proof_sha256=verify_completed(plan, job), **evidence)
                return
            if state not in LIVE:
                commit('continuation_terminal_requires_inspection', **evidence)
                raise SystemExit(1)
            commit('continuation_submitted', **evidence)
            time.sleep(30)
        commit('controller_allocation_ended_preserve_gpu_job')
        raise SystemExit(1)


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('first_gpu')
    main(parser.parse_args().first_gpu)
