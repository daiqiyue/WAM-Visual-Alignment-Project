"""Observe real50k/audits and fixed80rollouts; never restart GPU on observer timeout."""
import json
import subprocess
import time
import traceback
from v33.common import ROOT,now,sha,write
from v39.runtime import ARMS
from v39.finish_continuation import accounting,completed,FAILED
from .train import BASE,continuation_plan
PYTHON=str(ROOT/'phase1/envs/models/bin/python')

def run(name,*args):subprocess.check_call([PYTHON,'-u','-m','v46.'+name,*args])
def observe(status,**values):write(BASE/'controller_status.json',dict(status=status,utc=now(),controller_sha256=sha(__file__),no_GPU_restarts=True,no_training_beyond50000=True,**values))
def once():
    continuation_plan();jobs=json.loads((BASE/'jobs.json').read_text());training={k:v for k,v in jobs.items() if k not in ['controller','successor']}
    states=accounting(training)
    if any(v['state'].split()[0].rstrip('+') in FAILED for v in states.values()):
        observe('needs_recovery',scheduler=states,next_action='Inspect exact failed log; preserve actual updates/outcomes.');return True
    for step in [30000,40000,50000]:
        if all(completed(states[str(jobs[f'{arm}_verify{step}'])]) for arm in ARMS) and not (BASE/f'learning_at{step}/summary.json').exists():
            assert not (BASE/f'learning_at{step}').exists(),'Preserve incomplete analysis';run('analyze_learning','--through',str(step))
    if not all(completed(states[str(jobs[f'{arm}_verify50000'])]) for arm in ARMS):
        observe('waiting_both_actual50000_and_independent_audits',scheduler=states);return False
    if not (BASE/'evaluation_plan.json').exists():run('prepare_evaluation')
    path=BASE/'evaluation_jobs.json';evaluations=json.loads(path.read_text()) if path.exists() else {}
    if any(f'{arm}_shard0' not in evaluations for arm in ARMS):run('submit_evaluation','--stage','first');observe('first10_per_arm_submission_attempted');return False
    evaluation_states=accounting(evaluations)
    if any(v['state'].split()[0].rstrip('+') in FAILED for v in evaluation_states.values()):
        observe('evaluation_needs_recovery',scheduler=evaluation_states,policy_failures_not_retried=True);return True
    if len(evaluations)<8 and all(completed(evaluation_states[str(evaluations[f'{arm}_shard0'])]) for arm in ARMS):
        run('submit_evaluation','--stage','remaining');observe('remaining30_per_arm_submission_attempted_regardless_success');return False
    if len(evaluations)==8 and all(completed(v) for v in evaluation_states.values()):
        if not (BASE/'evaluation_completion.json').exists():run('analyze_evaluation')
        observe('completed_requires_agent_review',new_valid_rollouts=80);return True
    observe('fixed80_evaluation_running_or_pending',scheduler=evaluation_states);return False

def main():
    while True:
        try:
            if once():return
        except (subprocess.TimeoutExpired,subprocess.CalledProcessError) as error:
            observe('observation_or_command_error',error=str(error),traceback=traceback.format_exc())
            if isinstance(error,subprocess.CalledProcessError) and error.cmd[0]==PYTHON:raise
        except Exception:observe('needs_recovery',error=traceback.format_exc());raise
        time.sleep(60)
if __name__=='__main__':main()
