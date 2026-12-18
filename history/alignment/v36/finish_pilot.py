"""CPU controller: actual completion -> joint review -> locked development eval."""
import json
import subprocess
import time
import traceback

from v33.common import ROOT, digest, now, sha, write
from .review_pilot import accounting

BASE = ROOT / 'alignment/v36'
PYTHON = str(ROOT / 'phase1/envs/models/bin/python')
FAILED = {'FAILED', 'CANCELLED', 'TIMEOUT', 'OUT_OF_MEMORY', 'NODE_FAIL', 'BOOT_FAIL', 'DEADLINE'}


def run(module, *args):
    subprocess.check_call([PYTHON, '-u', '-m', 'v36.' + module, *args])


def observe(status, **values):
    write(BASE / 'continuation_status.json', dict(status=status, utc=now(),
        controller_sha256=sha(__file__), no_automatic_training_extension=True, **values))


def once():
    contract = json.loads((BASE / 'continuation_plan.json').read_text())
    assert contract['identity_sha256'] == digest({k: v for k, v in contract.items() if k != 'identity_sha256'})
    for relative, expected in contract['sources'].items():
        assert sha(ROOT / relative) == expected, relative
    jobs = json.loads((BASE / 'jobs.json').read_text())
    roles = ['online_current_pilot5000', 'distilled_current_pilot5000', 'inference_probe']
    scheduler = accounting({role: jobs[role] for role in roles})
    if any(value['state'].split()[0] in FAILED for value in scheduler.values()):
        observe('needs_recovery', scheduler=scheduler, policy_jobs_left_unchanged=True)
        return True
    if not all(value['state'] == 'COMPLETED' and value['exit_code'] == '0:0' for value in scheduler.values()):
        observe('waiting_for_actual_pilot_and_inference_completion', scheduler=scheduler)
        return False
    if not (BASE / 'pilot_review.json').exists():
        run('analyze_pilot')
        run('review_pilot')
    review = json.loads((BASE / 'pilot_review.json').read_text())
    if review['decision'] != 'run_prelocked_development':
        observe('needs_numerical_diagnosis', review_sha256=sha(BASE / 'pilot_review.json'))
        return True
    if not (BASE / 'evaluation_plan.json').exists():
        run('prepare_evaluation')
    path = BASE / 'evaluation_jobs.json'
    evaluations = json.loads(path.read_text()) if path.exists() else {}
    if not evaluations:
        run('submit_evaluation', '--stage', 'first')
        observe('first_evaluation_submitted_or_waiting_submit_capacity')
        return False
    first = str(evaluations['baseline5000_shard0'])
    states = accounting(evaluations)
    if any(value['state'].split()[0] in FAILED for value in states.values()):
        observe('evaluation_needs_recovery', scheduler=states, valid_policy_outcomes_preserved=True)
        return True
    if states[first]['state'] == 'COMPLETED' and states[first]['exit_code'] == '0:0' and len(evaluations) < 16:
        run('submit_evaluation', '--stage', 'remaining')
        observe('remaining_evaluations_submitted_or_waiting_submit_capacity', observed_jobs=len(evaluations))
        return False
    if len(evaluations) == 16 and all(value['state'] == 'COMPLETED' and value['exit_code'] == '0:0' for value in states.values()):
        if not (BASE / 'evaluation_completion.json').exists():
            run('analyze_evaluation')
        observe('development_evaluation_completed_requires_review', completed_rollouts=160)
        return True
    observe('evaluation_running_or_pending', scheduler=states, known_jobs=len(evaluations))
    return False


def main():
    while True:
        try:
            if once():
                return
        except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as error:
            # A transient observation is never permission to relaunch a GPU job.
            observe('command_error_requires_review', error=str(error), traceback=traceback.format_exc(),
                    GPU_jobs_not_restarted=True)
            # sbatch ambiguity is protected by persistent submission receipts.
            # Source/validation gates failing with exit1 require human-readable diagnosis.
            if isinstance(error, subprocess.CalledProcessError) and error.cmd[0] == PYTHON:
                return
        except Exception:
            observe('needs_recovery', error=traceback.format_exc(), GPU_jobs_not_restarted=True)
            raise
        time.sleep(60)


if __name__ == '__main__':
    main()
