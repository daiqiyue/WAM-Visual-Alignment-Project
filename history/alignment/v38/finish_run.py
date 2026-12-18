"""Observe real20k completion, render measured curves, then run fixed40 cases."""
import json
import subprocess
import time
import traceback

from v33.common import ROOT, digest, now, sha, write

BASE = ROOT / 'alignment/v38'
PYTHON = str(ROOT / 'phase1/envs/models/bin/python')
FAILED = {'FAILED', 'CANCELLED', 'TIMEOUT', 'OUT_OF_MEMORY', 'NODE_FAIL', 'BOOT_FAIL', 'PREEMPTED', 'DEADLINE'}


def accounting(jobs):
    ids = {str(job) for job in jobs.values()}
    raw = subprocess.check_output(['sacct', '-j', ','.join(sorted(ids)), '-n', '-P',
        '--format=JobIDRaw,State,ExitCode,ElapsedRaw'], text=True, timeout=45)
    result = {parts[0]: dict(state=parts[1], exit_code=parts[2], seconds=int(parts[3]))
        for line in raw.splitlines() if (parts := line.split('|'))[0] in ids}
    assert set(result) == ids, ('Scheduler observation incomplete; do not restart', raw)
    return result


def completed(state):
    return state['state'] == 'COMPLETED' and state['exit_code'] == '0:0'


def run(module, *args):
    subprocess.check_call([PYTHON, '-u', '-m', 'v38.' + module, *args])


def observe(status, **values):
    write(BASE / 'continuation_status.json', dict(status=status, utc=now(),
        controller_sha256=sha(__file__), no_automatic_further_training_beyond_fixed20k=True, **values))


def once():
    plan = json.loads((BASE / 'continuation_plan.json').read_text())
    assert plan['identity_sha256'] == digest({k: v for k, v in plan.items() if k != 'identity_sha256'})
    for path, expected in plan['sources'].items():
        assert sha(ROOT / path) == expected, path
    jobs = json.loads((BASE / 'jobs.json').read_text())
    roles = ['theia10000', 'verify10000', 'theia15000', 'verify15000',
             'theia20000', 'verify20000', 'deployment_probe']
    states = accounting({role: jobs[role] for role in roles})
    if any(state['state'].split()[0].rstrip('+') in FAILED for state in states.values()):
        observe('needs_recovery', scheduler=states,
            next_action='Inspect failed job log; preserve weights/valid trials. Do not relaunch solely on observation error.')
        return True
    for endpoint in [5000, 10000, 15000, 20000]:
        gate = endpoint == 5000 or completed(states[str(jobs[f'verify{endpoint}'])])
        snapshot = BASE / f'learning_at{endpoint}'
        if gate and not (snapshot / 'summary.json').exists():
            assert not snapshot.exists(), 'Preserve and investigate an incomplete plot snapshot before recovery'
            run('analyze_learning', '--through', str(endpoint))
    gates = ['theia20000', 'verify20000', 'deployment_probe']
    if not all(completed(states[str(jobs[role])]) for role in gates):
        observe('waiting_actual20k_and_independent_audit', scheduler=states)
        return False
    if not (ROOT / 'alignment/v37/evaluation_plan.json').exists():
        observe('waiting_matched_baseline20k_plan', scheduler=states)
        return False
    if not (BASE / 'evaluation_plan.json').exists():
        run('prepare_evaluation')
    path = BASE / 'evaluation_jobs.json'
    evaluations = json.loads(path.read_text()) if path.exists() else {}
    if not evaluations:
        run('submit_evaluation', '--stage', 'first')
        observe('first_evaluation_submission_attempted')
        return False
    evaluation_states = accounting(evaluations)
    if any(state['state'].split()[0].rstrip('+') in FAILED for state in evaluation_states.values()):
        observe('evaluation_needs_recovery', scheduler=evaluation_states, valid_outcomes_preserved=True)
        return True
    first = str(evaluations['full_head_theia_shard0'])
    if completed(evaluation_states[first]) and len(evaluations) < 4:
        run('submit_evaluation', '--stage', 'remaining')
        observe('remaining_evaluation_submission_attempted')
        return False
    if len(evaluations) == 4 and all(completed(state) for state in evaluation_states.values()):
        if not (ROOT / 'alignment/v37/evaluation_completion.json').exists():
            observe('candidate40_complete_waiting_matched_baseline_results', scheduler=evaluation_states)
            return False
        if not (BASE / 'evaluation_completion.json').exists():
            run('analyze_evaluation')
        observe('fixed20k_matchedTheia_and40trials_completed_requires_review', new_valid_rollouts=40,
            reused_reference_rollouts=40)
        return True
    observe('fixed40_evaluation_running_or_pending', scheduler=evaluation_states)
    return False


def main():
    while True:
        try:
            if once():
                return
        except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as error:
            observe('command_error_requires_review', error=str(error), traceback=traceback.format_exc(),
                GPU_jobs_not_restarted=True)
            if isinstance(error, subprocess.CalledProcessError) and error.cmd[0] == PYTHON:
                raise
        except Exception:
            observe('needs_recovery', error=traceback.format_exc(), GPU_jobs_not_restarted=True)
            raise
        time.sleep(60)


if __name__ == '__main__':
    main()
