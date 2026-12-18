"""Evaluation-only coordinator. This program cannot submit training jobs."""
import datetime
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time
import traceback

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'alignment/v80_native7500_evaluation'
ARMS=('none','current','future')
def now(): return datetime.datetime.now(datetime.timezone.utc).isoformat()
def read(p): return json.loads(Path(p).read_text())
def write(p,x):
    p=Path(p);tmp=p.with_suffix(p.suffix+'.partial');tmp.write_text(json.dumps(x,indent=2)+'\n');tmp.replace(p)
def query(args):
    for attempt in range(5):
        try:
            p=subprocess.run(args,cwd=ROOT,capture_output=True,text=True,timeout=45)
            if p.returncode: raise RuntimeError(p.stderr)
            return p.stdout
        except (subprocess.TimeoutExpired,RuntimeError):
            if attempt==4: raise
            time.sleep(10)
def terminal(job):
    raw=query(['sacct','-X','-n','-P','-j',str(job),'-o','JobIDRaw,State,ExitCode,ElapsedRaw,AllocTRES'])
    row=next((s.split('|') for s in raw.splitlines() if s.split('|')[0]==str(job)),None)
    if row is None or row[1] in ('RUNNING','PENDING','CONFIGURING','COMPLETING','SUSPENDED'): return None
    assert row[1:3]==['COMPLETED','0:0'],f'Infrastructure terminal {row}; no rerun or policy failure imputed'
    return dict(job=job,state='COMPLETED0:0',GPU_seconds=int(row[3]),allocation=row[4])
def submit(plan,jobs,key,script,args):
    assert script in ('deploy.sbatch','evaluate.sbatch')
    rows=[s.split('|') for s in query(['squeue','-u','researcher','-h','-o','%i|%j|%q']).splitlines() if s]
    assert not any(r[1]=='v80-'+key for r in rows),'Ambiguous live handle; no duplicate'
    if sum(r[2]=='coe-ice' for r in rows)>=50:return False
    intent=BASE/('intent_'+key+'.json');assert not intent.exists(),'Unresolved receipt; no duplicate'
    write(intent,dict(utc=now(),key=key,script=script,args=args,evaluation_plan_sha256=plan['identity_sha256']))
    env={k:v for k,v in os.environ.items() if k!='CUDA_VISIBLE_DEVICES'}
    cp=subprocess.run(['sbatch','--parsable','--job-name=v80-'+key,'--exclude='+plan['excluded_GPU_nodes']+',compute-node',str(ROOT/'alignment/v80_recovery_7159498/evaluate_with_capture.sbatch') if script=='evaluate.sbatch' else str(BASE/script),*args],cwd=ROOT,env=env,capture_output=True,text=True)
    with (BASE/'submission_attempts.jsonl').open('a') as f:f.write(json.dumps(dict(utc=now(),key=key,returncode=cp.returncode,stdout=cp.stdout,stderr=cp.stderr))+'\n')
    if cp.returncode:
        if 'QOSMaxSubmitJob' in cp.stderr:intent.unlink();return False
        raise RuntimeError(cp.stderr)
    job=int(cp.stdout.strip().split(';')[0]);jobs[key]=dict(job=job,completed=False)
    write(BASE/'jobs.json',jobs);write(intent,dict(**read(intent),job=job));print('Submitted evaluation-only',key,job,flush=True);return True
def proof(plan,jobs,key,arm,shard=None):
    item=jobs[key]
    if item['completed']:return True
    actual=terminal(item['job'])
    if actual is None:return False
    path=BASE/f'deployment_verified_{arm}.json' if shard is None else BASE/'evaluation'/arm/f'shard{shard}/status.json'
    p=read(path);assert p['status']=='completed' and p['checkpoint_sha256']==plan['models'][arm]['sha256']
    if shard is None:assert p['checkpoint_step']==7500 and p['evaluation_plan_sha256']==plan['identity_sha256']
    else:assert p['completed_trials']==20 and p['plan_sha256']==plan['identity_sha256']
    item.update(completed=True,accounting=actual);write(BASE/'jobs.json',jobs);return True
def run():
    lock=(BASE/'driver.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    from v80_native7500_evaluation.common import load_plan
    p=load_plan();assert p['new_training_updates']==0 and p['required_checkpoint_step']==7500
    cpu=read(BASE/'CPU_contracts_completed.json')
    assert cpu['status']=='completed' and cpu['valid_result_accepted'] and cpu['real_policy_failure_accepted']
    assert set(cpu['deliberate_corruptions_rejected'])=={'null_success','RNG_seed','checkpoint_sha256','counter_before'}
    status=dict(status='running',utc=now(),job=os.environ['SLURM_JOB_ID'],evaluation_plan_sha256=p['identity_sha256'],new_training_updates=0)
    start=time.monotonic()
    while time.monotonic()-start<17*3600:
        jobs=read(BASE/'jobs.json') if (BASE/'jobs.json').exists() else {}
        deployed=True
        for arm in ARMS:
            key='deploy-'+arm
            if key not in jobs:submit(p,jobs,key,'deploy.sbatch',['--arm',arm]);deployed=False
            elif not proof(p,jobs,key,arm):deployed=False
        if not deployed:
            status.update(status='actual7500_deployment_checks',last_checked_utc=now());write(BASE/'driver.json',status);time.sleep(30);continue
        # Clean precedes OOD, without selecting weights/methods/cases based on its scores.
        clean_done=all('clean-'+arm in jobs and proof(p,jobs,'clean-'+arm,arm,0) for arm in ARMS)
        tasks=[(a,0,'clean-'+a) for a in ARMS] if not clean_done else [(a,s,f'ood-{a}-s{s}') for s in range(1,7) for a in ARMS]
        for arm,shard,key in tasks:
            if key in jobs:proof(p,jobs,key,arm,shard)
        active=sum(not j['completed'] for k,j in jobs.items() if not k.startswith('deploy-'))
        for arm,shard,key in tasks:
            if key not in jobs and active<16 and submit(p,jobs,key,'evaluate.sbatch',['--arm',arm,'--shard',str(shard)]):active+=1
        done=sum(j['completed'] for k,j in jobs.items() if not k.startswith('deploy-'))
        status.update(status='evaluating_clean' if not clean_done else 'evaluating_fixed_OOD_development',last_checked_utc=now(),completed_shards=done,planned_shards=21)
        write(BASE/'driver.json',status)
        if done==21:
            with (BASE/'analyze_CPU.log').open('x') as out:
                cp=subprocess.run([str(ROOT/'phase1/envs/models/bin/python'),'-u','-m','v80_native7500_evaluation.analyze'],cwd=ROOT,stdout=out,stderr=subprocess.STDOUT)
            assert cp.returncode==0,'CPU analysis failed; preserve results, no GPU rerun'
            write(BASE/'GPU_accounting.json',dict(utc=now(),jobs=jobs,total_GPU_seconds=sum(j['accounting']['GPU_seconds'] for j in jobs.values()),scope='7500 deployments and420developmentrollouts only'))
            status.update(status='completed',ended_utc=now());write(BASE/'driver.json',status);return
        time.sleep(30)
    raise TimeoutError('Inspect existing handles; do not restart for observation timeout')
if __name__=='__main__':
    try:run()
    except Exception:
        write(BASE/'driver_failure.json',dict(utc=now(),traceback=traceback.format_exc(),no_automatic_retries=True,new_training_updates=0));raise
