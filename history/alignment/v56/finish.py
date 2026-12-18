"""Advance at most one live5k segment per arm, never retry a failed GPU."""
import json
import subprocess
import time
import traceback
from .common import BASE, ARMS, STOPS, execution_plan, now, write

TERMINAL_FAILURE = {'FAILED','CANCELLED','TIMEOUT','OUT_OF_MEMORY','NODE_FAIL','BOOT_FAIL','PREEMPTED','DEADLINE','REVOKED'}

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
    ids = {str(value) for key, value in jobs.items() if key != 'controller'}
    raw = subprocess.check_output(['sacct', '-j', ','.join(sorted(ids)), '-n', '-P',
                                   '--format=JobIDRaw,State,ExitCode,ElapsedRaw'], text=True, timeout=45)
    result = {p[0]: dict(state=p[1], exit_code=p[2], seconds=int(p[3]))
              for line in raw.splitlines() if (p := line.split('|'))[0] in ids}
    assert set(result) == ids, 'Observation incomplete; no GPU failure or restart inferred'
    return result


def once():
    identity = execution_plan()
    jobs = json.loads((BASE / 'jobs.json').read_text())
    observed = {k:v for k,v in jobs.items() if k not in ['controller','successor']}
    states = accounting(observed)
    completed = lambda key: key in observed and states[str(observed[key])]['state'] == 'COMPLETED' and states[str(observed[key])]['exit_code'] == '0:0'
    if any(v['state'].split()[0].rstrip('+') in TERMINAL_FAILURE for v in states.values()):
        write(BASE / 'controller_status.json', dict(status='needs_recovery_no_GPU_retry', utc=now(),scheduler=states))
        return True
    assert completed('preflight')
    for arm in ARMS:
        for target in STOPS:
            key = f'{arm}_to{target}'
            if target > 5000:
                previous = f'{arm}_to{target-5000}_verify'
                if not completed(previous):
                    break
                proof = json.loads((BASE / f'{arm}_endpoint_{target-5000}_verified.json').read_text())
                assert proof['status'] == 'completed'
            if key not in jobs:
                if not submit(jobs, key, ['--exclude='+identity['excluded_GPU_nodes'],
                    '--job-name=v56-'+arm+'-'+str(target),'alignment/v56/train.sbatch',
                    '--arm',arm,'--target',str(target)]):
                    break
            if key+'_verify' not in jobs:
                if not submit(jobs, key+'_verify', ['--dependency=afterok:'+str(jobs[key]),
                    '--job-name=v56-verify-'+arm+'-'+str(target),'alignment/v56/verify.sbatch',
                    '--arm',arm,'--target',str(target)]):
                    break
            if not completed(key+'_verify'):
                break
    if all(completed(f'{arm}_to20000_verify') for arm in ARMS):
        write(BASE / 'controller_status.json', dict(status='both20k_completed_requires_deployment_then_fixed_evaluation',
            utc=now(),scheduler=states,new_development_rollouts=0,no_more_training_admitted=True))
        return True
    write(BASE / 'controller_status.json', dict(status='paired20k_running_or_pending',utc=now(),scheduler=states,
        no_GPU_retry=True,no_training_beyond20000=True,evaluation='fixed140perarm_planned_notrun'))
    return False


def main():
    while True:
        try:
            if once():return
        except (subprocess.TimeoutExpired,subprocess.CalledProcessError):
            write(BASE/'controller_status.json',dict(status='observation_error_not_GPU_failure',utc=now(),error=traceback.format_exc(),no_GPU_retry=True))
        except Exception:
            write(BASE/'controller_status.json',dict(status='needs_recovery',utc=now(),error=traceback.format_exc(),no_GPU_retry=True))
            raise
        time.sleep(60)

if __name__=='__main__':main()
