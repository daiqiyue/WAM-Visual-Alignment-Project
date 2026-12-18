"""Follow locked main jobs through evaluation without inventing training completion."""
import json
import subprocess
import time
import traceback
from .common import BASE, ROOT, now, write
from .main_train import execution_plan
from .prepare_evaluation import pipeline_plan

PYTHON = str(ROOT / 'phase1/envs/models/bin/python')


def accounting(jobs):
    ids = {str(v) for v in jobs.values()}
    raw = subprocess.check_output(['sacct', '-j', ','.join(sorted(ids)), '-n', '-P',
        '--format=JobIDRaw,State,ExitCode,ElapsedRaw'], text=True, timeout=45)
    result = {p[0]: dict(state=p[1], exit_code=p[2], seconds=int(p[3]))
        for line in raw.splitlines() if (p := line.split('|'))[0] in ids}
    assert set(result) == ids, 'Incomplete observation is not a GPU failure or restart authorization'
    return result


def terminal_failure(states):
    return any(v['state'].split()[0].rstrip('+') in
        {'FAILED', 'CANCELLED', 'TIMEOUT', 'OUT_OF_MEMORY', 'NODE_FAIL', 'BOOT_FAIL', 'PREEMPTED'} for v in states.values())


def completed(value):
    return value['state'] == 'COMPLETED' and value['exit_code'] == '0:0'


def run(name, *args):
    subprocess.check_call([PYTHON, '-u', '-m', 'v51.' + name, *args])


def observe(status, **values):
    write(BASE / 'main_controller_status.json', dict(status=status, utc=now(),
        no_automatic_more_training_after20000=True, no_GPU_restart=True, **values))


def once():
    execution_plan(); pipeline_plan()
    jobs = {k: v for k, v in json.loads((BASE / 'main_jobs.json').read_text()).items() if k != 'controller'}
    states = accounting(jobs)
    if terminal_failure(states):
        observe('needs_recovery', scheduler=states, next_action='Inspect failed stage, preserve weights and valid trials'); return True
    if not all(completed(states[str(jobs[f'verify{step}'])]) for step in [5000, 10000, 15000, 20000]):
        observe('waiting_actual20000_and_independent_audits', scheduler=states); return False
    if not (BASE / 'evaluation_plan.json').exists(): run('prepare_evaluation')
    path = BASE / 'evaluation_jobs.json'; evaluations = json.loads(path.read_text()) if path.exists() else {}
    if not evaluations:
        run('submit_evaluation', '--stage', 'first'); observe('first20_submission_attempted'); return False
    evaluation_states = accounting(evaluations)
    if terminal_failure(evaluation_states):
        observe('evaluation_needs_recovery', scheduler=evaluation_states, valid_outcomes_preserved=True); return True
    if completed(evaluation_states[str(evaluations['dinov3_shard0'])]) and len(evaluations) < 7:
        run('submit_evaluation', '--stage', 'remaining'); observe('remaining120_submission_attempted_regardless_success'); return False
    if len(evaluations) == 7 and all(completed(v) for v in evaluation_states.values()):
        if not (BASE / 'evaluation_completion.json').exists(): run('analyze_evaluation')
        observe('completed_requires_agent_review', new_valid_rollouts=140, reused_control_rollouts=280); return True
    observe('fixed140_evaluation_running_or_pending', scheduler=evaluation_states); return False


def main():
    while True:
        try:
            if once(): return
        except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as error:
            observe('observation_or_command_error', error=str(error), traceback=traceback.format_exc())
            if isinstance(error, subprocess.CalledProcessError) and error.cmd[0] == PYTHON: raise
        except Exception:
            observe('needs_recovery', error=traceback.format_exc()); raise
        time.sleep(60)


if __name__ == '__main__':
    main()
