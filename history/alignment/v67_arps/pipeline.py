"""Only the requested three-arm fixed20k experiment and fixed development evaluation."""
import json,subprocess,time,traceback
from pathlib import Path
from .common import BASE,ROOT,ARMS,plan,now,write,sha,digest,location
PYTHON=str(ROOT/'phase1/envs/models/bin/python')
FAILURES={'FAILED','CANCELLED','TIMEOUT','OUT_OF_MEMORY','NODE_FAIL','BOOT_FAIL','PREEMPTED','DEADLINE','REVOKED'}

def accounting(jobs):
    ids={str(x) for x in jobs.values()}
    raw=subprocess.check_output(['sacct','-X','-n','-P','-j',','.join(sorted(ids)),'-o','JobIDRaw,State,ExitCode,ElapsedRaw'],text=True,timeout=45)
    result={p[0]:dict(state=p[1],exit=p[2],seconds=int(p[3])) for s in raw.splitlines() if (p:=s.split('|'))[0] in ids}
    assert set(result)==ids,'Missing accounting is not permission to resubmit'
    return result

def submit(jobs,key,args,registry='jobs.json'):
    if key in jobs:return True
    folder=BASE/'submission_receipts'/key;folder.mkdir(parents=True,exist_ok=True)
    attempts=sorted(folder.glob('intent_*.json'))
    for intent in attempts:
        receipt=intent.with_name(intent.name.replace('intent_','result_'));assert receipt.exists(),('Ambiguous submission, reconcile first',intent)
        old=json.loads(receipt.read_text())
        if old['returncode']==0:
            jobs[key]=int(old['stdout'].strip().split(';')[0]);write(BASE/registry,jobs);return True
        assert old['capacity_only'],old
    command=['sbatch','--parsable',*args];index=len(attempts)
    write(folder/f'intent_{index:03d}.json',dict(utc=now(),command=command))
    r=subprocess.run(command,text=True,capture_output=True,timeout=45)
    capacity=bool(r.returncode and any(t in r.stderr for t in ['QOSMaxSubmitJobPerUserLimit','AssocMaxSubmitJobLimit','Job violates accounting/QOS policy']))
    write(folder/f'result_{index:03d}.json',dict(utc=now(),returncode=r.returncode,stdout=r.stdout,stderr=r.stderr,capacity_only=capacity))
    if r.returncode:
        if capacity:return False
        raise RuntimeError(r.stderr)
    jobs[key]=int(r.stdout.strip().split(';')[0]);write(BASE/registry,jobs);return True

def observe(status,**kwargs):write(BASE/'pipeline_status.json',dict(status=status,utc=now(),innovation_weight=0,no_automatic_other_experiments=True,**kwargs))

def run(module,*args):subprocess.check_call([PYTHON,'-u','-m','v67_arps.'+module,*args])

def once():
    science=plan();jobs=json.loads((BASE/'jobs.json').read_text());states=accounting(jobs)
    if any(s['state'].split()[0].rstrip('+') in FAILURES for s in states.values()):
        observe('needs_recovery_preserve_all_results_no_blind_GPU_retry',scheduler=states);return True
    completed=lambda key:key in jobs and str(jobs[key]) in states and states[str(jobs[key])]['state']=='COMPLETED' and states[str(jobs[key])]['exit']=='0:0'
    if not completed('calibrate_GPU'):
        observe('waiting_actual_fullC0_calibration',scheduler=states);return False
    calibration=json.loads((BASE/'calibration_completed.json').read_text());assert calibration['all_trainable_parameters_unchanged']
    for arm in ARMS:
        if not submit(jobs,arm+'_qual_GPU',['--exclude='+science['excluded_GPU_nodes'],'--job-name=v67-qual-'+arm,'alignment/v67_arps/qualify.sbatch','--arm',arm]):return False
        if not submit(jobs,arm+'_qual_CPU',['--dependency=afterok:'+str(jobs[arm+'_qual_GPU']),'--job-name=v67-verify-qual-'+arm,'alignment/v67_arps/verify.sbatch','--arm',arm,'--target','16','--qualification']):return False
    # Newly submitted jobs are observed on the next pass, never declared completed.
    if not all(completed(arm+'_qual_CPU') for arm in ARMS):
        observe('waiting_three_actual_GPU_and_CPU_qualifications',jobs=jobs,scheduler=states);return False
    if not (BASE/'qualification_all_verified.json').exists():
        proofs=[json.loads((BASE/(arm+'_qualification_verified.json')).read_text()) for arm in ARMS]
        hashes={p['initial_all_trainables_sha256'] for p in proofs};assert len(hashes)==1
        first=[json.loads((location(arm,16,True)/'updates.jsonl').read_text().splitlines()[0]) for arm in ARMS]
        for name in ['sample','action_loss','video_loss']:assert len({str(r[name]) for r in first})==1,(name,first)
        write(BASE/'qualification_all_verified.json',dict(status='completed',utc=now(),plan_sha256=science['identity_sha256'],common_initial_all_trainables_sha256=next(iter(hashes)),all_three_fullC0_restoration_and_sampler_passed=True,first_native_primary_losses_exact=True,alignment_weight=calibration['alignment_weight'],innovation_weight=0,proofs=proofs))
    for arm in ARMS:
        for target in [5000,10000,15000,20000]:
            args=['--exclude='+science['excluded_GPU_nodes'],'--job-name=v67-'+arm+'-'+str(target)]
            if target>5000:args+=['--dependency=afterok:'+str(jobs[f'{arm}_{target-5000}_CPU'])]
            args+=['alignment/v67_arps/train.sbatch','--arm',arm,'--target',str(target)]
            if not submit(jobs,f'{arm}_{target}_GPU',args):return False
            if not submit(jobs,f'{arm}_{target}_CPU',['--dependency=afterok:'+str(jobs[f'{arm}_{target}_GPU']),'--job-name=v67-verify-'+arm+'-'+str(target),'alignment/v67_arps/verify.sbatch','--arm',arm,'--target',str(target)]):return False
    if not all(completed(f'{arm}_20000_CPU') for arm in ARMS):
        observe('fixed_three20k_training_running_or_pending',jobs=jobs,scheduler=states);return False
    if not (BASE/'evaluation_plan.json').exists():run('prepare_evaluation')
    path=BASE/'evaluation_jobs.json';ev=json.loads(path.read_text()) if path.exists() else {};evstates=accounting(ev) if ev else {}
    if any(s['state'].split()[0].rstrip('+') in FAILURES for s in evstates.values()):
        observe('evaluation_needs_recovery_preserve_valid_policy_failures',scheduler=evstates);return True
    done=lambda key:key in ev and str(ev[key]) in evstates and evstates[str(ev[key])]['state']=='COMPLETED' and evstates[str(ev[key])]['exit']=='0:0'
    for arm in ARMS:
        if not submit(ev,arm+'_shard0',['--exclude='+science['excluded_GPU_nodes'],'--job-name=v67-eval-'+arm+'-0','alignment/v67_arps/evaluate.sbatch','--arm',arm,'--shard','0'],registry='evaluation_jobs.json'):return False
        if done(arm+'_shard0'):
            status=json.loads((BASE/'evaluation'/arm/'shard0/status.json').read_text());assert status['status']=='completed' and status['completed_trials']==20
            for shard in range(1,7):
                if not submit(ev,arm+'_shard'+str(shard),['--exclude='+science['excluded_GPU_nodes'],'--job-name=v67-eval-'+arm+'-'+str(shard),'alignment/v67_arps/evaluate.sbatch','--arm',arm,'--shard',str(shard)],registry='evaluation_jobs.json'):return False
    if len(ev)==21 and all(done(k) for k in ev):
        if not (BASE/'evaluation_completion.json').exists():run('analyze_evaluation')
        observe('completed_fixed_three_arm_experiment',new_valid_rollouts=420);return True
    observe('fixed420_development_evaluation_running_or_pending',jobs=ev,scheduler=evstates);return False

def main():
    binding=json.loads((BASE/'pipeline_execution_plan.json').read_text())
    for name,h in binding['sources'].items():assert sha(ROOT/name)==h,name
    while True:
        try:
            if once():return
        except (subprocess.TimeoutExpired,subprocess.CalledProcessError) as error:
            observe('command_or_observation_error',error=str(error),traceback=traceback.format_exc())
            if isinstance(error,subprocess.CalledProcessError) and error.cmd[0]==PYTHON:raise
        except Exception:
            observe('needs_recovery',error=traceback.format_exc());raise
        time.sleep(60)
if __name__=='__main__':main()
