"""Observe real50k paired endpoints; never auto-admit a treatment or retry GPU."""
import json
import subprocess
import time
import traceback
from v33.common import ROOT, now, sha, write
from .train import BASE, ARMS
from .prepare_evaluation import pipeline_plan

PYTHON = str(ROOT / 'phase1/envs/models/bin/python')
FAILED = {'FAILED', 'CANCELLED', 'TIMEOUT', 'OUT_OF_MEMORY', 'NODE_FAIL', 'BOOT_FAIL', 'PREEMPTED', 'DEADLINE'}


def accounting(jobs):
    ids = {str(j) for j in jobs.values()}
    raw = subprocess.check_output(['sacct', '-j', ','.join(sorted(ids)), '-n', '-P',
        '--format=JobIDRaw,State,ExitCode,ElapsedRaw'], text=True, timeout=45)
    result = {p[0]: dict(state=p[1], exit_code=p[2], seconds=int(p[3]))
        for line in raw.splitlines() if (p := line.split('|'))[0] in ids}
    assert set(result) == ids, ('Incomplete observation; do not restart GPU', raw)
    return result


def completed(value):
    return value['state'] == 'COMPLETED' and value['exit_code'] == '0:0'


def run(module, *args):
    subprocess.check_call([PYTHON, '-u', '-m', 'v42.' + module, *args])


def observe(status, **values):
    write(BASE / 'controller_status.json', dict(status=status, utc=now(), controller_sha256=sha(__file__),
        no_automatic_treatment_admission=True, no_automatic_training_beyond50000=True, **values))


def once():
    pipeline_plan()
    jobs = json.loads((BASE / 'jobs.json').read_text())
    training = {k: v for k, v in jobs.items() if k not in ['controller', 'pipeline_preflight']}
    states = accounting(training)
    if any(v['state'].split()[0].rstrip('+') in FAILED for v in states.values()):
        observe('needs_recovery', scheduler=states, next_action='Inspect authoritative failed logs; preserve valid evidence')
        return True
    required = {f'{arm}_verify50000' for arm in ARMS}
    if not required <= jobs.keys():
        observe('baseline_continuation_live_waiting_Theia_actual20k_and_agent_admission', scheduler=states,
            Theia20k_review_available=(BASE / 'full_head_theia_review20k.json').exists())
        return False
    for step in [30000, 40000, 50000]:
        if all(completed(states[str(jobs[f'{arm}_verify{step}'])]) for arm in ARMS):
            snapshot = BASE / f'learning_at{step}'
            if not (snapshot / 'summary.json').exists():
                assert not snapshot.exists(), 'Preserve partial plot snapshots for review'
                run('analyze_learning', '--through', str(step))
    if not all(completed(states[str(jobs[k])]) for k in required):
        observe('waiting_both_actual50000_and_independent_audits', scheduler=states)
        return False
    if not (BASE / 'evaluation_plan.json').exists():
        run('prepare_evaluation')
    path = BASE / 'evaluation_jobs.json'
    evaluations = json.loads(path.read_text()) if path.exists() else {}
    if any(f'{arm}_shard0' not in evaluations for arm in ARMS):
        run('submit_evaluation', '--stage', 'first'); observe('first_shards_submission_attempted')
        return False
    evaluation_states = accounting(evaluations)
    if any(v['state'].split()[0].rstrip('+') in FAILED for v in evaluation_states.values()):
        observe('evaluation_needs_recovery', scheduler=evaluation_states, valid_outcomes_preserved=True)
        return True
    if len(evaluations) < 8 and all(completed(evaluation_states[str(evaluations[f'{arm}_shard0'])]) for arm in ARMS):
        run('submit_evaluation', '--stage', 'remaining'); observe('remaining_shards_attempted_regardless_success')
        return False
    if len(evaluations) == 8 and all(completed(v) for v in evaluation_states.values()):
        if not (BASE / 'evaluation_completion.json').exists():
            run('analyze_evaluation')
        observe('completed_requires_agent_review', new_valid_rollouts=80)
        return True
    observe('fixed80_evaluation_running_or_pending', scheduler=evaluation_states)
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
