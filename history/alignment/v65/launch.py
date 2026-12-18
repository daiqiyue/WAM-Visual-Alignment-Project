"""Receipt-safe fixed four-segment submission, after actual CPU admission only."""
import json
from pathlib import Path
import subprocess
import time
from v33.common import digest,now,sha,write
from .common import BASE,ROOT,execution_plan


def submit(jobs,key,arguments):
    if key in jobs:return True
    folder=BASE/'submission_receipts'/key;folder.mkdir(parents=True,exist_ok=True)
    attempts=sorted(folder.glob('intent_*.json'))
    for intent in attempts:
        receipt=intent.with_name(intent.name.replace('intent_','result_'))
        assert receipt.exists(),('Reconcile ambiguous submission before retry',intent)
        old=json.loads(receipt.read_text())
        if old['returncode']==0:
            jobs[key]=int(old['stdout'].strip().split(';')[0]);write(BASE/'jobs.json',jobs);return True
        assert old.get('retryable_capacity'),old
    command=['sbatch','--parsable',*arguments];index=len(attempts)
    write(folder/f'intent_{index:03d}.json',dict(utc=now(),command=command))
    result=subprocess.run(command,capture_output=True,text=True,timeout=45)
    capacity=bool(result.returncode and any(x in result.stderr for x in ['QOSMaxSubmitJobPerUserLimit','AssocMaxSubmitJobLimit','Job violates accounting/QOS policy']))
    write(folder/f'result_{index:03d}.json',dict(utc=now(),returncode=result.returncode,stdout=result.stdout,stderr=result.stderr,retryable_capacity=capacity))
    if result.returncode:
        if capacity:return False
        raise RuntimeError(result.stderr)
    jobs[key]=int(result.stdout.strip().split(';')[0]);write(BASE/'jobs.json',jobs);return True


def main():
    identity=execution_plan();p=json.loads((BASE/'launch_execution_plan.json').read_text())
    assert p['identity_sha256']==digest({k:v for k,v in p.items() if k!='identity_sha256'})
    assert p['science_plan_sha256']==identity['identity_sha256']
    for f,h in p['sources'].items():assert sha(ROOT/f)==h,f
    admission=json.loads((BASE/'preflight_completed.json').read_text())
    assert admission['status']=='completed' and admission['execution_plan_sha256']==identity['identity_sha256']
    raw=subprocess.check_output(['sacct','-X','-n','-P','-j',str(admission['CPU_job']),'-o','JobIDRaw,State,ExitCode'],text=True,timeout=45)
    assert any(s.split('|')[:3]==[str(admission['CPU_job']),'COMPLETED','0:0'] for s in raw.splitlines()),raw
    while True:
        jobs=json.loads((BASE/'jobs.json').read_text());complete=True
        for target in [5000,10000,15000,20000]:
            gpu=f'train{target}';cpu=f'verify{target}'
            args=['--exclude='+identity['excluded_GPU_nodes'],'--job-name=v65-csa-'+str(target)]
            if target>5000:args+=['--dependency=afterok:'+str(jobs[f'verify{target-5000}'])]
            args+=['alignment/v65/train.sbatch','--arm','csa_attention','--target',str(target)]
            if not submit(jobs,gpu,args):complete=False;break
            if not submit(jobs,cpu,['--job-name=v65-verify-'+str(target),'--dependency=afterok:'+str(jobs[gpu]),'alignment/v65/verify.sbatch','--arm','csa_attention','--target',str(target)]):complete=False;break
        write(BASE/'submission_status.json',dict(utc=now(),status='all_fixed20k_training_segments_submitted' if complete else 'waiting_actual_submission_capacity',jobs=jobs,main_training_completed=False,new_rollouts=0,no_automatic_beyond20k=True))
        if complete:return
        time.sleep(60)


if __name__=='__main__':main()
