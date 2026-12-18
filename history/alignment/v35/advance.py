"""Roll candidate segments and paired evaluation forward using actual Slurm state."""
from argparse import ArgumentParser
import fcntl
import json
import os
from pathlib import Path
import socket
import shutil
import subprocess
import time

from v33.common import ROOT, now, sha, write
from v34 import safe_storage
from v34.submit_ready import EXCLUDED
from . import progress
from v34.pairing_recovery import recover as recover_pairing

BASE = ROOT / 'alignment/v35'
FAILURES = {'FAILED', 'CANCELLED', 'TIMEOUT', 'OUT_OF_MEMORY', 'NODE_FAIL',
            'BOOT_FAIL', 'DEADLINE', 'PREEMPTED', 'REVOKED'}


def job_entries(jobs):
    return {key: value for key, value in jobs.items()
            if key in ['probe', 'training_qualification'] or key.startswith('projected_to')
            or key.startswith('eval_projected_') or key.startswith('pairing_diagnostic_')}


def evaluation_exclusions():
    path = BASE / 'evaluation_resource_policy.json'
    additions = json.loads(path.read_text())['additional_excluded_nodes'] if path.exists() else []
    return ','.join(dict.fromkeys([*EXCLUDED.split(','), *additions]))


def scheduler_states(jobs):
    ids = ','.join(str(value) for value in job_entries(jobs).values())
    raw = subprocess.check_output(['sacct', '-j', ids, '-n', '-P',
                                  '--format=JobIDRaw,State,ExitCode'], text=True)
    return {line.split('|')[0]: dict(state=line.split('|')[1].split()[0],
                                    exit_code=line.split('|')[2])
            for line in raw.splitlines() if line.split('|')[0].isdigit()}


def run_cpu(module, *arguments):
    directory = BASE / 'infrastructure_executions' / os.environ.get('SLURM_JOB_ID', 'manual') / f'{module}-{time.time_ns()}'
    directory.mkdir(parents=True, exist_ok=False)
    source = BASE / (module + '.py')
    shutil.copyfile(source, directory / source.name)
    write(directory / 'execution.json', dict(utc=now(), module=module, arguments=arguments,
                                             source_sha256=sha(source)))
    subprocess.check_call([str(ROOT / 'phase1/envs/models/bin/python'), '-m', 'v35.' + module,
                           *arguments], env=dict(os.environ, OMP_NUM_THREADS='2'))


def submit(jobs, key, batch, arguments, time_limit):
    safe_storage.BASE = BASE
    safe_storage.storage_check(1_000_000_000)
    result = subprocess.run(['sbatch', '--parsable', '--exclude=' + evaluation_exclusions(),
        '--time=' + time_limit, '--job-name=v35-' + key, batch, *arguments], text=True, capture_output=True)
    if result.returncode:
        with (BASE / 'submission_failures.jsonl').open('a') as stream:
            stream.write(json.dumps(dict(utc=now(), key=key, stderr=result.stderr,
                                         returncode=result.returncode)) + '\n')
        if 'QOSMaxSubmitJobPerUserLimit' in result.stderr:
            return False
        raise RuntimeError(result.stderr)
    jobs[key] = int(result.stdout.strip().split(';')[0])
    write(BASE / 'jobs.json', jobs)
    print(json.dumps(dict(submitted=key, job=jobs[key])), flush=True)
    return True


def advance_training(jobs, states):
    for stop in [5000, 10000, 15000, 20000]:
        key = f'projected_to{stop}'
        out = BASE / 'outputs' / f'projected_full_to{stop:05d}_attempt0/warm_theia/seed0'
        if key not in jobs:
            assert stop > 5000 and not out.exists()
            policy_path = BASE / 'resource_policy.json'
            policy = json.loads(policy_path.read_text()) if policy_path.exists() else {}
            hours = policy.get('future_segment_hours', 4)
            submit(jobs, key, 'alignment/v35/full_train.sbatch', ['--stop', str(stop)], f'{hours:02d}:00:00')
            return
        if states.get(str(jobs[key])) != dict(state='COMPLETED', exit_code='0:0'):
            return
        proof = BASE / 'verification' / f'{stop:05d}_completed.json'
        if not proof.exists():
            run_cpu('verify_training', '--stop', str(stop))
        assert json.loads(proof.read_text())['status'] == 'completed'
        if stop < 20000:
            next_out = BASE / 'outputs' / f'projected_full_to{stop + 5000:05d}_attempt0/warm_theia/seed0'
            log = next_out / 'updates.jsonl'
            continued = BASE / 'verification' / f'{stop:05d}_continuation.json'
            if log.exists() and log.read_bytes().rpartition(b'\n')[0] and not continued.exists():
                run_cpu('verify_training', '--stop', str(stop), '--continuation')


def advance_evaluation(jobs):
    hold_path = BASE / 'submission_holds.json'
    held = set(json.loads(hold_path.read_text())['keys']) if hold_path.exists() else set()
    proof_path = BASE / 'verification/20000_completed.json'
    if not proof_path.exists():
        return
    proof = json.loads(proof_path.read_text())
    checkpoint = proof['checkpoint']
    assert sha(checkpoint) == proof['checkpoint_sha256']
    plan = json.loads((BASE / 'training_plan.json').read_text())
    model = dict(checkpoint=checkpoint, sha256=proof['checkpoint_sha256'], step=20000,
                 source='v35 prelocked clean-only endpoint', training_job=proof['scheduler']['job'])
    path = BASE / 'evaluation_models.json'
    lock = dict(plan_sha256=plan['identity_sha256'], models=dict(projected=model))
    if path.exists():
        assert json.loads(path.read_text()) == lock
    else:
        write(path, lock)
    for shard in range(7):
        key = f'eval_projected_{shard}'
        if key in held:
            continue
        if key in jobs:
            continue
        reference = ROOT / f'alignment/v34/evaluation/baseline/shard{shard}/status.json'
        if not reference.exists():
            continue
        state = json.loads(reference.read_text())
        if state['status'] != 'completed' or state['completed_trials'] != 20:
            continue
        if not submit(jobs, key, 'alignment/v35/evaluate_repair.sbatch',
                      ['--arm', 'projected', '--shard', str(shard), '--resume'], '01:30:00'):
            return


def controls_ready():
    jobs = []
    for arm in ['baseline', 'patch', 'cross_view']:
        for shard in range(7):
            path = ROOT / f'alignment/v34/evaluation/{arm}/shard{shard}/status.json'
            if not path.exists():
                return False
            state = json.loads(path.read_text())
            if state['status'] != 'completed' or state['completed_trials'] != 20:
                return False
            jobs.append(str(state['job_id']))
    raw = subprocess.check_output(['sacct', '-j', ','.join(jobs), '-n', '-P',
                                  '--format=JobIDRaw,State,ExitCode'], text=True)
    completed = {line.split('|')[0] for line in raw.splitlines()
                 if line.split('|')[1:3] == ['COMPLETED', '0:0']}
    return set(jobs) <= completed


def main():
    parser = ArgumentParser()
    parser.add_argument('--once', action='store_true')
    args = parser.parse_args()
    lock = (BASE / 'advance.lock').open('a+')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    identity = dict(pid=os.getpid(), host=socket.gethostname(), started_utc=now(),
                    scheduler_job=os.environ.get('SLURM_JOB_ID'), source_sha256=sha(__file__))
    directory = BASE / 'infrastructure_executions' / os.environ.get('SLURM_JOB_ID', 'manual') / f'advance-{time.time_ns()}'
    directory.mkdir(parents=True, exist_ok=False)
    for name in ['advance.py', 'progress.py', 'advance.sbatch']:
        shutil.copyfile(BASE / name, directory / name)
    for name in ['pairing_recovery.py', 'submit_ready.py']:
        shutil.copyfile(ROOT / 'alignment/v34' / name, directory / name)
    write(directory / 'execution.json', identity)
    write(BASE / 'advance_identity.json', identity)
    while True:
        try:
            jobs = json.loads((BASE / 'jobs.json').read_text())
            states = scheduler_states(jobs)
            failed = {key: states[str(job)] for key, job in job_entries(jobs).items()
                      if str(job) in states and (states[str(job)]['state'] in FAILURES
                      or states[str(job)]['state'] == 'COMPLETED' and states[str(job)]['exit_code'] != '0:0')}
            failed = {key: state for key, state in failed.items()
                      if not recover_pairing(BASE, dict(key=key, job=jobs[key], **state))}
            jobs = json.loads((BASE / 'jobs.json').read_text())
            if failed:
                write(BASE / 'advance_status.json', dict(**identity, utc=now(),
                    status='needs_recovery', failures=failed, remaining_jobs_left_running=True))
                return
            advance_training(jobs, states)
            advance_evaluation(jobs)
            progress.main()
            status = json.loads((BASE / 'STATUS.json').read_text())
            write(BASE / 'advance_status.json', dict(**identity, utc=now(),
                status='single_cycle_completed' if args.once else 'running',
                actual_updates=status['actual_main_training_updates'],
                valid_rollouts=status['new_closedloop_trials'], registered_jobs=job_entries(jobs)))
            complete = all(states.get(str(jobs.get(f'eval_projected_{shard}'))) ==
                dict(state='COMPLETED', exit_code='0:0') for shard in range(7))
            if complete and controls_ready():
                run_cpu('analyze_evaluation')
                write(BASE / 'advance_status.json', dict(**identity, utc=now(),
                    status='stage_completed', valid_rollouts=140, research_objective_requires_result_review=True))
                return
        except subprocess.CalledProcessError as error:
            command = Path(error.cmd[0]).name if isinstance(error.cmd, list) else str(error.cmd)
            if command not in ['squeue', 'sacct', 'du']:
                write(BASE / 'advance_status.json', dict(**identity, utc=now(),
                    status='needs_recovery', command=error.cmd, returncode=error.returncode))
                raise
            write(BASE / 'advance_status.json', dict(**identity, utc=now(),
                status='observation_retry', command=error.cmd, returncode=error.returncode))
        if args.once:
            return
        time.sleep(60)


if __name__ == '__main__':
    main()
