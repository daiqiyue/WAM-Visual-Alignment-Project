"""Wait for actual two20k endpoints, then run all fixed cases regardless of success."""
import json
import subprocess
import time
import traceback
from ..common import ROOT,BASE,ARMS,execution_plan,now,write
from .prepare import pipeline_plan

PYTHON=str(ROOT/'phase1/envs/models/bin/python')
FAILURES={'FAILED','CANCELLED','TIMEOUT','OUT_OF_MEMORY','NODE_FAIL','BOOT_FAIL','PREEMPTED','DEADLINE','REVOKED'}

def submit(jobs, key, arguments):
    if key in jobs:
        return True
    folder = BASE / 'evaluation_submission_receipts' / key
    folder.mkdir(parents=True, exist_ok=True)
    attempts = sorted(folder.glob('intent_*.json'))
    for path in attempts:
        receipt = path.with_name(path.name.replace('intent_', 'result_'))
        assert receipt.exists(), f'Ambiguous submission must be reconciled, never blindly restarted: {path}'
        result = json.loads(receipt.read_text())
        if result['returncode'] == 0:
            jobs[key] = int(result['stdout'].strip().split(';')[0])
            write(BASE / 'evaluation_jobs.json', jobs)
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
    write(BASE / 'evaluation_jobs.json', jobs)
    return True



def accounting(jobs):
    ids={str(v) for v in jobs.values()}
    if not ids:return {}
    raw=subprocess.check_output(['sacct','-j',','.join(sorted(ids)),'-n','-P','--format=JobIDRaw,State,ExitCode,ElapsedRaw'],text=True,timeout=45)
    result={p[0]:dict(state=p[1],exit_code=p[2],seconds=int(p[3])) for line in raw.splitlines() if (p:=line.split('|'))[0] in ids}
    assert set(result)==ids,'IncompleteobservationisnotGPUfailure'
    return result


def observe(status,**values):
    write(BASE/'evaluation_controller_status.json',dict(status=status,utc=now(),no_GPU_retry=True,**values))


def run(name):
    subprocess.check_call([PYTHON,'-u','-m','v56.closedloop.'+name])


def once():
    science=execution_plan();pipeline_plan()
    main_jobs={k:v for k,v in json.loads((BASE/'jobs.json').read_text()).items() if k not in ['controller','successor']}
    main_states=accounting(main_jobs)
    if any(v['state'].split()[0].rstrip('+') in FAILURES for v in main_states.values()):
        observe('main_needs_recovery_no_evaluation_started',scheduler=main_states);return True
    complete_main=lambda key: key in main_jobs and main_states[str(main_jobs[key])]['state']=='COMPLETED' and main_states[str(main_jobs[key])]['exit_code']=='0:0'
    if not all(complete_main(arm+'_to20000_verify') for arm in ARMS):
        observe('waiting_actual_both20k_CPUverified',scheduler=main_states);return False
    if not (BASE/'evaluation_plan.json').exists():run('prepare')
    path=BASE/'evaluation_jobs.json';jobs=json.loads(path.read_text()) if path.exists() else {}
    states=accounting(jobs)
    if any(v['state'].split()[0].rstrip('+') in FAILURES for v in states.values()):
        observe('evaluation_needs_recovery_preserve_all_valid_outcomes',scheduler=states);return True
    complete=lambda key:key in jobs and str(jobs[key]) in states and states[str(jobs[key])]['state']=='COMPLETED' and states[str(jobs[key])]['exit_code']=='0:0'
    for arm in ARMS:
        first=arm+'_shard0'
        if first not in jobs:
            if not submit(jobs,first,['--exclude='+science['excluded_GPU_nodes'],'--job-name=v56-eval-'+arm+'-0',
                'alignment/v56/closedloop/evaluate.sbatch','--arm',arm,'--shard','0']):break
        if complete(first):
            status=json.loads((BASE/'evaluation'/arm/'shard0/status.json').read_text())
            assert status['status']=='completed' and status['completed_trials']==20
            contract=status['inference_contract'];assert contract['label_teacher_absent'] and contract['attention_capture_absent']
            for shard in range(1,7):
                key=arm+'_shard'+str(shard)
                if key not in jobs and not submit(jobs,key,['--exclude='+science['excluded_GPU_nodes'],
                    '--job-name=v56-eval-'+arm+'-'+str(shard),'alignment/v56/closedloop/evaluate.sbatch',
                    '--arm',arm,'--shard',str(shard)]):break
    if len(jobs)==14 and all(complete(key) for key in jobs):
        if not (BASE/'evaluation_completion.json').exists():run('analyze')
        observe('completed_requires_agent_review',new_valid_rollouts=280,reused_controls=280,scheduler=states);return True
    observe('fixed280_development_running_or_pending',scheduler=states,new_jobs=jobs)
    return False


def main():
    while True:
        try:
            if once():return
        except (subprocess.TimeoutExpired,subprocess.CalledProcessError) as error:
            observe('observation_or_command_error_not_GPU_failure',error=traceback.format_exc())
            if isinstance(error,subprocess.CalledProcessError) and error.cmd[0]==PYTHON:raise
        except Exception:
            observe('needs_recovery',error=traceback.format_exc());raise
        time.sleep(60)

if __name__=='__main__':main()
