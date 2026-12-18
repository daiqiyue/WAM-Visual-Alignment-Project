"""Watch real checkpoints, then fixed80 paired cases; never restart on timeout."""
import json
import subprocess
import time
import traceback
from v33.common import ROOT, now, sha, write
from .runtime import BASE, ARMS
from .continue_train import continuation_plan

PYTHON = str(ROOT / 'phase1/envs/models/bin/python')
FAILED = {'FAILED', 'CANCELLED', 'TIMEOUT', 'OUT_OF_MEMORY', 'NODE_FAIL', 'BOOT_FAIL', 'PREEMPTED', 'DEADLINE'}


def accounting(jobs):
    ids = {str(j) for j in jobs.values()}
    raw = subprocess.check_output(['sacct', '-j', ','.join(sorted(ids)), '-n', '-P',
        '--format=JobIDRaw,State,ExitCode,ElapsedRaw'], text=True, timeout=45)
    values = {p[0]: dict(state=p[1], exit_code=p[2], seconds=int(p[3]))
        for line in raw.splitlines() if (p := line.split('|'))[0] in ids}
    assert set(values) == ids, ('Incomplete observation; do not restart GPU', raw)
    return values


def completed(value):
    return value['state'] == 'COMPLETED' and value['exit_code'] == '0:0'


def run(module, *args):
    subprocess.check_call([PYTHON, '-u', '-m', 'v39.' + module, *args])


def observe(status, **values):
    write(BASE / 'continuation_controller_status.json', dict(status=status, utc=now(),
        controller_sha256=sha(__file__), no_automatic_training_beyond20000=True, **values))


def once():
    continuation_plan()
    jobs = json.loads((BASE / 'continuation_jobs.json').read_text())
    training = {k: v for k, v in jobs.items() if k != 'controller'}
    states = accounting(training)
    if any(v['state'].split()[0].rstrip('+') in FAILED for v in states.values()):
        observe('needs_recovery', scheduler=states, next_action='Inspect logs; preserve completed segments/valid trials')
        return True
    for step in [5000, 10000, 15000, 20000]:
        gate = step == 5000 or all(completed(states[str(jobs[f'{arm}_verify{step}'])]) for arm in ARMS)
        snapshot = BASE / f'learning_at{step}'
        if gate and not (snapshot / 'summary.json').exists():
            assert not snapshot.exists(), 'Preserve and investigate incomplete analysis'
            run('analyze_continuation_learning', '--through', str(step))
    if not all(completed(states[str(jobs[f'{arm}_verify20000'])]) for arm in ARMS):
        observe('waiting_both_actual20000_and_independent_audits', scheduler=states)
        return False
    if not (BASE / 'continuation_evaluation_plan.json').exists():
        run('prepare_continuation_evaluation')
    path = BASE / 'continuation_evaluation_jobs.json'
    evaluations = json.loads(path.read_text()) if path.exists() else {}
    if any(f'{arm}_shard0' not in evaluations for arm in ARMS):
        run('submit_continuation_evaluation', '--stage', 'first')
        observe('first_shards_submission_attempted')
        return False
    evaluation_states = accounting(evaluations)
    if any(v['state'].split()[0].rstrip('+') in FAILED for v in evaluation_states.values()):
        observe('evaluation_needs_recovery', scheduler=evaluation_states, valid_outcomes_preserved=True)
        return True
    if len(evaluations) < 8 and all(completed(evaluation_states[str(evaluations[f'{arm}_shard0'])]) for arm in ARMS):
        run('submit_continuation_evaluation', '--stage', 'remaining')
        observe('remaining_shards_submission_attempted_regardless_success')
        return False
    if len(evaluations) == 8 and all(completed(v) for v in evaluation_states.values()):
        if not (BASE / 'continuation_evaluation_completion.json').exists():
            run('analyze_continuation_evaluation')
        observe('completed_requires_agent_review', new_valid_rollouts=80)
        return True
    observe('fixed80_evaluations_running_or_pending', scheduler=evaluation_states)
    return False


def main():
    while True:
        try:
            if once():
                return
        except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as error:
            observe('observation_or_command_error', error=str(error), traceback=traceback.format_exc(), GPU_jobs_not_restarted=True)
            if isinstance(error, subprocess.CalledProcessError) and error.cmd[0] == PYTHON:
                raise
        except Exception:
            observe('needs_recovery', error=traceback.format_exc(), GPU_jobs_not_restarted=True)
            raise
        time.sleep(60)


if __name__ == '__main__':
    main()
