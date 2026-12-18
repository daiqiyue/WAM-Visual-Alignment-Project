"""Advance the locked training/evaluation plan while observing real Slurm jobs."""
from argparse import ArgumentParser
import fcntl
import json
import os
from pathlib import Path
import socket
import subprocess
import time

from .common import BASE, ROOT, load_plan, now, storage_check, write
from . import progress, submit_ready, submit_evaluation
from .execution import read_status
from .pairing_recovery import recover as recover_pairing

TERMINAL_FAILURES = {'FAILED', 'CANCELLED', 'TIMEOUT', 'OUT_OF_MEMORY', 'NODE_FAIL',
                     'BOOT_FAIL', 'DEADLINE', 'PREEMPTED', 'REVOKED'}


def scheduler_failures():
    jobs = json.loads((BASE / 'jobs.json').read_text())
    names = {str(job): key for key, job in jobs.items() if isinstance(job, int)}
    raw = subprocess.check_output(['sacct', '-j', ','.join(names), '-n', '-P',
        '--format=JobIDRaw,State,ExitCode'], text=True)
    failures = []
    for line in raw.splitlines():
        job, state, code = line.split('|')[:3]
        if job in names and state.split()[0] in TERMINAL_FAILURES:
            failures.append(dict(job=int(job), key=names[job], state=state, exit_code=code))
    return failures


def evaluation_complete():
    for arm in submit_ready.ARMS:
        for shard in range(7):
            status = read_status(BASE / 'evaluation' / arm / f'shard{shard}/status.json')
            if status.get('status') != 'completed' or status.get('completed_trials') != 20:
                return False
    return True


def run_cpu(module):
    subprocess.check_call([str(ROOT / 'phase1/envs/models/bin/python'), '-m', 'v34.safe_run', module],
                          env=dict(os.environ, OMP_NUM_THREADS='2'))


def main():
    parser = ArgumentParser()
    parser.add_argument('--once', action='store_true')
    args = parser.parse_args()
    lock = (BASE / 'advance.lock').open('a+')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    plan = load_plan('training_plan.json')
    identity = dict(pid=os.getpid(), host=socket.gethostname(), started_utc=now(),
                    plan_sha256=plan['identity_sha256'], source=__file__,
                    scheduler_job=os.environ.get('SLURM_JOB_ID'))
    write(BASE / 'advance_identity.json', identity)
    previous_milestones = None
    last_analysis = 0.
    while True:
        try:
            failures = scheduler_failures()
            failures = [failure for failure in failures if not recover_pairing(BASE, failure)]
            if failures:
                write(BASE / 'advance_status.json', dict(**identity, status='needs_recovery',
                      utc=now(), failures=failures, remaining_jobs_left_running=True))
                print(json.dumps(dict(status='needs_recovery', failures=failures)), flush=True)
                return
            storage_check(3_000_000_000)
            submit_ready.main()
            submit_evaluation.main()
            progress.main()
            state = json.loads((BASE / 'STATUS.json').read_text())
            milestones = {arm: value['latest_total_updates'] // 1000 for arm, value in state['methods'].items()}
            if milestones != previous_milestones and time.monotonic() - last_analysis > 600:
                run_cpu('analyze_training')
                run_cpu('accounting')
                previous_milestones = milestones
                last_analysis = time.monotonic()
            record = dict(**identity, utc=now(), status='running',
                actual_updates={arm: value['latest_total_updates'] for arm, value in state['methods'].items()},
                live_jobs=state['live_jobs'])
            write(BASE / 'advance_status.json', record)
            with (BASE / 'advance_events.jsonl').open('a') as stream:
                stream.write(json.dumps(record) + '\n')
            if evaluation_complete():
                run_cpu('analyze_training')
                run_cpu('accounting')
                run_cpu('analyze_evaluation')
                write(BASE / 'advance_status.json', dict(**identity, status='stage_completed', utc=now(),
                    valid_rollouts=840, research_objective_requires_result_review=True))
                return
        except subprocess.CalledProcessError as error:
            # A failed observation never changes the state of an existing GPU job.
            command = error.cmd[0] if isinstance(error.cmd, list) else str(error.cmd)
            if Path(command).name not in {'squeue', 'sacct', 'du'}:
                raise
            write(BASE / 'advance_status.json', dict(**identity, status='observation_retry', utc=now(),
                command=error.cmd, returncode=error.returncode))
            print(json.dumps(dict(status='observation_retry', command=error.cmd)), flush=True)
        if args.once:
            return
        time.sleep(60)


if __name__ == '__main__':
    main()
