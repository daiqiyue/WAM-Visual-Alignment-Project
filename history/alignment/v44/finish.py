"""Observe true endpoints and launch fixed140 only after every correctness gate."""
import json
import subprocess
import time
import traceback
from .common import BASE,ROOT,now,sha,write
from .full_driver import execution_plan

PYTHON=str(ROOT/'phase1/envs/models/bin/python')
FAILED={'FAILED','CANCELLED','TIMEOUT','OUT_OF_MEMORY','NODE_FAIL','BOOT_FAIL','PREEMPTED','DEADLINE'}


def accounting(jobs):
    ids={str(j) for j in jobs.values()};raw=subprocess.check_output(['sacct','-j',','.join(sorted(ids)),'-n','-P',
        '--format=JobIDRaw,State,ExitCode,ElapsedRaw'],text=True,timeout=45)
    result={p[0]:dict(state=p[1],exit_code=p[2],seconds=int(p[3])) for line in raw.splitlines() if (p:=line.split('|'))[0] in ids}
    assert set(result)==ids,('Incomplete observation; do not restartGPU',raw)
    return result


def completed(value):return value['state']=='COMPLETED' and value['exit_code']=='0:0'
def run(module,*args):subprocess.check_call([PYTHON,'-u','-m','v44.'+module,*args])
def observe(status,**values):write(BASE/'controller_status.json',dict(status=status,utc=now(),controller_sha256=sha(__file__),**values))


def once():
    execution_plan();jobs=json.loads((BASE/'jobs.json').read_text())
    watched={k:v for k,v in jobs.items() if k!='controller'};states=accounting(watched)
    if any(v['state'].split()[0].rstrip('+') in FAILED for v in states.values()):
        observe('needs_recovery',scheduler=states,next_action='Inspect exacterror; preserve priorstates/trials; no automatic restart');return True
    for step in [5000,10000,15000,20000]:
        snapshot=BASE/f'learning_at{step}'
        if completed(states[str(jobs[f'verify{step}'])]) and not (snapshot/'summary.json').exists():
            assert not snapshot.exists(),'Preserve incomplete plot snapshot before recovery'
            run('analyze_learning','--through',str(step))
    if not all(completed(states[str(jobs[k])]) for k in ['verify20000','deployment_GPU','reference_pairs_CPU']):
        observe('waiting_actual_training_and_independent_gates',scheduler=states);return False
    if not (BASE/'evaluation_plan.json').exists():run('prepare_evaluation')
    path=BASE/'evaluation_jobs.json';evaluations=json.loads(path.read_text()) if path.exists() else {}
    if not evaluations:run('submit_evaluation','--stage','first');observe('first20_submission_attempted');return False
    evaluation_states=accounting(evaluations)
    if any(v['state'].split()[0].rstrip('+') in FAILED for v in evaluation_states.values()):
        observe('evaluation_needs_recovery',scheduler=evaluation_states,valid_outcomes_preserved=True);return True
    if len(evaluations)<7 and completed(evaluation_states[str(evaluations['delta_shard0'])]):
        run('submit_evaluation','--stage','remaining');observe('remaining120_attempted_regardless_success');return False
    if len(evaluations)==7 and all(completed(v) for v in evaluation_states.values()):
        if not (BASE/'evaluation_completion.json').exists():run('analyze_evaluation')
        observe('completed_requires_agent_review',new_valid_rollouts=140,reused_control_rollouts=280);return True
    observe('fixed140_evaluation_running_or_pending',scheduler=evaluation_states);return False


def main():
    while True:
        try:
            if once():return
        except (subprocess.TimeoutExpired,subprocess.CalledProcessError) as error:
            observe('observation_or_command_error',error=str(error),traceback=traceback.format_exc(),GPU_jobs_not_restarted=True)
            if isinstance(error,subprocess.CalledProcessError) and error.cmd[0]==PYTHON:raise
        except Exception:
            observe('needs_recovery',error=traceback.format_exc(),GPU_jobs_not_restarted=True);raise
        time.sleep(60)


if __name__=='__main__':main()
