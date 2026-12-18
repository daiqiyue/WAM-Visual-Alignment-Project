"""Follow finite qualification under real Slurm limits; never submit main training."""
import json
import subprocess
import time
import traceback
from .common import ROOT, BASE, ARMS, plan, now, write

TERMINAL_FAILURE = {'FAILED', 'CANCELLED', 'TIMEOUT', 'OUT_OF_MEMORY', 'NODE_FAIL',
                    'BOOT_FAIL', 'PREEMPTED', 'DEADLINE', 'REVOKED'}


def submit(jobs, key, arguments):
    if key in jobs:
        return True
    folder = BASE / 'submission_receipts' / key
    folder.mkdir(parents=True, exist_ok=True)
    attempts = sorted(folder.glob('intent_*.json'))
    for path in attempts:
        receipt = path.with_name(path.name.replace('intent_', 'result_'))
        assert receipt.exists(), f'Ambiguous submission must be reconciled, never blindly restarted: {path}'
        result = json.loads(receipt.read_text())
        if result['returncode'] == 0:
            jobs[key] = int(result['stdout'].strip().split(';')[0])
            write(BASE / 'jobs.json', jobs)
            return True
    index = len(attempts)
    arguments = ['sbatch', '--parsable', *arguments]
    write(folder / f'intent_{index:03d}.json', dict(utc=now(), arguments=arguments))
    result = subprocess.run(arguments, text=True, capture_output=True, timeout=45)
    write(folder / f'result_{index:03d}.json', dict(utc=now(), returncode=result.returncode,
          stdout=result.stdout, stderr=result.stderr))
    if result.returncode:
        if any(value in result.stderr for value in ['QOSMaxSubmitJobPerUserLimit',
                                                    'QOSMaxJobsPerUserLimit', 'Job violates accounting/QOS policy']):
            return False
        raise RuntimeError(result.stderr)
    jobs[key] = int(result.stdout.strip().split(';')[0])
    write(BASE / 'jobs.json', jobs)
    return True


def accounting(jobs):
    ids = {str(value) for key, value in jobs.items() if key not in ['controller','successor']}
    raw = subprocess.check_output(['sacct', '-j', ','.join(sorted(ids)), '-n', '-P',
                                   '--format=JobIDRaw,State,ExitCode,ElapsedRaw'], text=True, timeout=45)
    result = {p[0]: dict(state=p[1], exit_code=p[2], seconds=int(p[3]))
              for line in raw.splitlines() if (p := line.split('|'))[0] in ids}
    assert set(result) == ids, 'Observation incomplete; no GPU failure or restart inferred'
    return result


def once():
    identity = plan()
    jobs = json.loads((BASE / 'jobs.json').read_text())
    states = accounting(jobs)
    if any(value['state'].split()[0].rstrip('+') in TERMINAL_FAILURE for value in states.values()):
        write(BASE / 'controller_status.json', dict(status='needs_recovery', utc=now(),
              scheduler=states, GPU_restart_authorized=False))
        return True
    complete = lambda key: key in jobs and states.get(str(jobs[key]), {}).get('state') == 'COMPLETED' and states[str(jobs[key])]['exit_code'] == '0:0'
    assert complete('preflight')
    for stage in ['smoke16', 'smallfit512']:
        if stage == 'smallfit512' and not all(complete(arm + '_smoke16_verify') for arm in ARMS):
            break
        for arm in ARMS:
            key = arm + '_' + stage
            if key not in jobs:
                duration = '00:30:00' if stage == 'smoke16' else '01:00:00'
                if not submit(jobs, key, ['--exclude=' + identity['excluded_GPU_nodes'],
                           '--time=' + duration, '--job-name=v60-' + arm + '-' + stage,
                           'alignment/v60/train.sbatch', '--arm', arm, '--stage', stage]):
                    break
            if key + '_verify' not in jobs:
                if not submit(jobs, key + '_verify', ['--dependency=afterok:' + str(jobs[key]),
                           '--job-name=v60-verify-' + arm + '-' + stage,
                           'alignment/v60/verify.sbatch', '--arm', arm, '--stage', stage]):
                    break
    if all(complete(arm + '_smallfit512_verify') for arm in ARMS):
        for arm in ARMS:
            result = json.loads((BASE / f'{arm}_smallfit512_verified.json').read_text())
            assert result['status'] == 'completed' and result['plan_sha256'] == identity['identity_sha256']
        write(BASE / 'controller_status.json', dict(status='qualification_completed_requires_agent_review',
              utc=now(), main_training_admitted=False, new_rollouts=0, scheduler=states))
        return True
    write(BASE / 'controller_status.json', dict(status='qualification_running_or_pending',
          utc=now(), scheduler=states, main_training_admitted=False, no_GPU_restart=True))
    return False


def main():
    while True:
        try:
            if once():
                return
        except (subprocess.TimeoutExpired, subprocess.CalledProcessError):
            write(BASE / 'controller_status.json', dict(status='observation_error_not_GPU_failure',
                  utc=now(), error=traceback.format_exc(), no_GPU_restart=True))
        except Exception:
            write(BASE / 'controller_status.json', dict(status='needs_recovery',
                  utc=now(), error=traceback.format_exc(), no_GPU_restart=True))
            raise
        time.sleep(60)


if __name__ == '__main__':
    main()
