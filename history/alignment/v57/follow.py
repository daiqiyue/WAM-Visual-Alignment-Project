"""Receipt-protected camera evaluation; outcomes never control case admission."""
import json
import subprocess
import time
import traceback
from .common import ROOT, BASE, ARMS, load_plan, now, write

FAILURES = {'FAILED', 'CANCELLED', 'TIMEOUT', 'OUT_OF_MEMORY', 'NODE_FAIL', 'BOOT_FAIL', 'PREEMPTED', 'DEADLINE', 'REVOKED'}


def accounting(jobs):
    ids = {str(j) for j in jobs.values()}
    if not ids:
        return {}
    raw = subprocess.check_output(['sacct', '-X', '-j', ','.join(sorted(ids)), '-n', '-P',
                                   '--format=JobIDRaw,State,ExitCode,ElapsedRaw'], text=True, timeout=45)
    states = {p[0]: dict(state=p[1], exit_code=p[2], seconds=int(p[3]))
              for line in raw.splitlines() if (p := line.split('|'))[0] in ids}
    assert set(states) == ids, 'Incomplete observation is not GPU failure'
    return states


def submit(jobs, key, arguments):
    if key in jobs:
        return True
    folder = BASE / 'submission_receipts' / key
    folder.mkdir(parents=True, exist_ok=True)
    intents = sorted(folder.glob('intent_*.json'))
    for intent in intents:
        path = intent.with_name(intent.name.replace('intent_', 'result_'))
        assert path.exists(), ('Reconcile ambiguous submission, never blind retry', intent)
        value = json.loads(path.read_text())
        if value['returncode'] == 0:
            jobs[key] = int(value['stdout'].strip().split(';')[0])
            write(BASE / 'evaluation_jobs.json', jobs)
            return True
    index = len(intents)
    command = ['sbatch', '--parsable', *arguments]
    write(folder / f'intent_{index:03d}.json', dict(utc=now(), command=command))
    result = subprocess.run(command, capture_output=True, text=True, timeout=45)
    write(folder / f'result_{index:03d}.json', dict(returncode=result.returncode, stdout=result.stdout, stderr=result.stderr))
    if result.returncode:
        if any(t in result.stderr for t in ['QOSMaxSubmitJobPerUserLimit', 'AssocMaxSubmitJobLimit',
                                            'QOSMaxJobsPerUserLimit', 'Job violates accounting/QOS policy']):
            return False
        raise RuntimeError(result.stderr)
    jobs[key] = int(result.stdout.strip().split(';')[0])
    write(BASE / 'evaluation_jobs.json', jobs)
    return True


def observe(status, **values):
    write(BASE / 'controller_status.json', dict(status=status, utc=now(), no_automatic_GPU_retry=True, **values))


def once():
    plan = load_plan()
    controllers = json.loads((BASE / 'controller_jobs.json').read_text())
    preflight = accounting({'preflight': controllers['preflight']})[str(controllers['preflight'])]
    if preflight['state'] in FAILURES:
        observe('CPU_preflight_failed_no_GPU_submitted', scheduler=preflight)
        return True
    if preflight['state'] != 'COMPLETED':
        observe('waiting_actual_CPU_preflight', scheduler=preflight)
        return False
    assert preflight['exit_code'] == '0:0'
    proof = json.loads((BASE / 'preflight_completed.json').read_text())
    assert proof['status'] == 'completed_CPU_preflight' and proof['plan_sha256'] == plan['identity_sha256']
    path = BASE / 'evaluation_jobs.json'
    jobs = json.loads(path.read_text()) if path.exists() else {}
    states = accounting(jobs)
    if any(v['state'].split()[0].rstrip('+') in FAILURES for v in states.values()):
        observe('infrastructure_needs_review_preserve_valid_outcomes', scheduler=states)
        return True
    complete = lambda key: key in jobs and str(jobs[key]) in states and states[str(jobs[key])]['state'] == 'COMPLETED' and states[str(jobs[key])]['exit_code'] == '0:0'
    for arm in ARMS:
        if arm != 'baseline' and not all(complete('baseline_shard' + str(s)) for s in range(3)):
            break
        for shard in range(3):
            key = arm + '_shard' + str(shard)
            if key not in jobs and not submit(jobs, key, ['--exclude=' + plan['excluded_GPU_nodes'],
                '--job-name=v57-camera-' + arm + '-' + str(shard), 'alignment/v57/evaluate.sbatch',
                '--arm', arm, '--shard', str(shard)]):
                observe('waiting_submission_capacity', scheduler=states)
                return False
    if len(jobs) == 15 and all(complete(key) for key in jobs):
        if not (BASE / 'evaluation_completion.json').exists():
            subprocess.check_call([str(ROOT / 'phase1/envs/models/bin/python'), '-u', '-m', 'v57.analyze'])
        observe('completed_requires_agent_review', valid_new_rollouts=150, scheduler=states)
        return True
    observe('fixed150_camera_development_running_or_pending', scheduler=states, jobs=jobs,
            admission='All baselines must pass infrastructure first; successes never used for admission')
    return False


def main():
    while True:
        try:
            if once():
                return
        except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as error:
            observe('observation_or_command_error_not_GPU_failure', error=traceback.format_exc())
            if isinstance(error, subprocess.CalledProcessError) and error.cmd[0].endswith('/python'):
                raise
        except Exception:
            observe('needs_recovery', error=traceback.format_exc())
            raise
        time.sleep(60)


if __name__ == '__main__':
    main()
