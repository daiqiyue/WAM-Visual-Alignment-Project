"""CPU-only wait -> strict20k deployment -> prelocked420 development evaluations."""
import datetime,fcntl,hashlib,json,os,pathlib,subprocess,time,traceback
ROOT=pathlib.Path(__file__).resolve().parents[3]
BASE=ROOT/'alignment/v73_native_evaluation'
TRAIN=ROOT/'alignment/v72_native_anchor'
ARMS=('none','current','future')
RESOURCE=BASE/'resource_h100_v2'

def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def read(p):return json.loads(pathlib.Path(p).read_text())
def sha(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def write(p,x):
    p=pathlib.Path(p);t=p.with_suffix(p.suffix+f'.partial.{os.getpid()}');t.write_text(json.dumps(x,indent=2)+'\n');t.replace(p)
def query(args):
    for attempt in range(5):
        try:
            p=subprocess.run(args,cwd=ROOT,text=True,capture_output=True,timeout=45)
            if p.returncode:raise RuntimeError(p.stderr)
            return p.stdout
        except (subprocess.TimeoutExpired,RuntimeError):
            if attempt==4:raise
            time.sleep(10)
def cpu(module,log,args=()):
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',OMP_NUM_THREADS='1',
        PYTHONPATH=':'.join(str(ROOT/p) for p in ['alignment','alignment/scripts','alignment/env_overlay','phase1','phase1/scripts']))
    with log.open('x') as stream:
        cp=subprocess.run([str(ROOT/'phase1/envs/models/bin/python'),'-u','-m',module,*args],cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT)
    assert cp.returncode==0,f'CPU gate failed; inspect{log}; no GPUretry'
def state(job):
    raw=query(['sacct','-X','-n','-P','-j',str(job),'-o','JobIDRaw,State,ExitCode,ElapsedRaw,AllocTRES'])
    row=next((x.split('|') for x in raw.splitlines() if x.split('|')[0]==str(job)),None)
    if row is None or row[1] in ['PENDING','RUNNING','CONFIGURING','COMPLETING','SUSPENDED']:return None
    assert row[1:3]==['COMPLETED','0:0'],f'Actual terminal infrastructure failure job{job}: {row}; preserve results, do not retry'
    return dict(job=job,seconds=int(row[3]),allocation=row[4],state='COMPLETED0:0')
def submit(plan,jobs,key,script,args):
    queue=[s.split('|') for s in query(['squeue','-u','researcher','-h','-o','%i|%j|%q']).splitlines() if s.strip()]
    name='v73-'+key
    assert not any(r[1]==name for r in queue),'Ambiguous previous submission; inspect receipt rather than duplicate'
    if sum(r[2]=='coe-ice' for r in queue)>=50:return False
    intent=BASE/f'eval_intent_{key}.json';assert not intent.exists(),'Unresolved submission intent; no duplicate'
    write(intent,dict(utc=now(),key=key,script=str(script),args=args,plan=plan['identity_sha256']))
    env={k:v for k,v in os.environ.items() if k!='CUDA_VISIBLE_DEVICES'}
    cp=subprocess.run(['sbatch','--parsable','--job-name='+name,'--exclude='+plan['excluded_GPU_nodes'],str(script),*args],cwd=ROOT,env=env,capture_output=True,text=True)
    with (BASE/'evaluation_submission_attempts.jsonl').open('a') as f:f.write(json.dumps(dict(utc=now(),key=key,returncode=cp.returncode,stdout=cp.stdout,stderr=cp.stderr))+'\n')
    if cp.returncode:
        if 'QOSMaxSubmitJob' in cp.stderr:intent.unlink();return False
        raise RuntimeError(cp.stderr)
    job=int(cp.stdout.strip().split(';')[0]);jobs[key]=dict(job=job,completed=False);write(BASE/'evaluation_jobs.json',jobs)
    write(intent,dict(**read(intent),job=job));print('Submitted',key,job,flush=True);return True

def run():
    lock=(BASE/'evaluation_driver.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    training=read(TRAIN/'main_execution_plan.json');manifest=read(BASE/'case_manifest.json')
    assert read(RESOURCE/'probe16_verified.json')['status']=='completed'
    contract_path=BASE/'evaluation_driver_contract.json'
    if contract_path.exists():contract=read(contract_path)
    else:
        files=[pathlib.Path(__file__),RESOURCE/'deploy20k.sbatch',RESOURCE/'evaluate20k.sbatch',RESOURCE/'probe16_verified.json',BASE/'case_manifest.json']
        frozen=dict(read(BASE/'probe16_plan.json')['sources'])
        frozen.update({str(f.relative_to(ROOT)):sha(f) for f in files})
        contract=dict(utc=now(),source_main_plan_sha256=training['identity_sha256'],case_manifest_sha256=manifest['identity_sha256'],
            sources=frozen,max_active_rollout_jobs=6,
            required_checkpoint_step=20000,new_training_updates=0,planned_scored_rollouts=420,
            role='single-seed exposeddevelopment; never fullPlus or unseenfinal',actual_failures_never_retried=True)
        contract['identity_sha256']=hashlib.sha256(json.dumps(contract,sort_keys=True,separators=(',',':')).encode()).hexdigest();write(contract_path,contract)
    assert contract['identity_sha256']==hashlib.sha256(json.dumps({k:v for k,v in contract.items() if k!='identity_sha256'},sort_keys=True,separators=(',',':')).encode()).hexdigest()
    assert contract['source_main_plan_sha256']==training['identity_sha256'] and contract['case_manifest_sha256']==manifest['identity_sha256']
    for f,h in contract['sources'].items():assert sha(ROOT/f)==h,f
    status=dict(status='waiting_for_verified20k_models',utc=now(),pid=os.getpid(),contract_sha256=contract['identity_sha256'],new_training_updates=0)
    write(BASE/'evaluation_driver.json',status);started=time.monotonic()
    while time.monotonic()-started<14*86400:
        all_models=TRAIN/'main_all_verified.json'
        if not all_models.exists():
            status.update(last_checked_utc=now(),status='waiting_for_verified20k_models');write(BASE/'evaluation_driver.json',status);time.sleep(30);continue
        assert read(all_models)['main_plan_sha256']==training['identity_sha256']
        for f,h in contract['sources'].items():assert sha(ROOT/f)==h,f
        if not (BASE/'evaluation_plan.json').exists():cpu('v73_native_evaluation.prepare',BASE/'prepare20k_CPU.log',['--phase','evaluation20k'])
        plan=read(BASE/'evaluation_plan.json');assert plan['case_manifest_sha256']==manifest['identity_sha256']
        assert plan['training_main_plan_sha256']==training['identity_sha256']
        jobs=read(BASE/'evaluation_jobs.json') if (BASE/'evaluation_jobs.json').exists() else {}
        deployed=True
        for arm in ARMS:
            key='d20k-'+arm
            if key not in jobs:submit(plan,jobs,key,RESOURCE/'deploy20k.sbatch',['--arm',arm]);deployed=False;continue
            if not jobs[key]['completed']:
                actual=state(jobs[key]['job'])
                if actual is None:deployed=False;continue
                proof=read(BASE/f'deployment_verified_{arm}.json')
                assert proof['status']=='completed' and proof['checkpoint_step']==20000 and proof['checkpoint_sha256']==plan['models'][arm]['sha256']
                assert proof['evaluation_plan_sha256']==plan['identity_sha256']
                jobs[key].update(completed=True,accounting=actual);write(BASE/'evaluation_jobs.json',jobs)
        if not deployed:
            status.update(status='deploying_actual20k_models',last_checked_utc=now());write(BASE/'evaluation_driver.json',status);time.sleep(30);continue
        tasks=[(arm,shard,f'e20k-{arm}-s{shard}') for shard in range(7) for arm in ARMS]
        for arm,shard,key in tasks:
            if key in jobs and not jobs[key]['completed']:
                actual=state(jobs[key]['job'])
                if actual:
                    proof=read(BASE/'evaluation'/arm/f'shard{shard}/status.json')
                    assert proof['status']=='completed' and proof['completed_trials']==20 and proof['plan_sha256']==plan['identity_sha256']
                    assert proof['checkpoint_sha256']==plan['models'][arm]['sha256']
                    jobs[key].update(completed=True,accounting=actual);write(BASE/'evaluation_jobs.json',jobs)
        active=sum(key in jobs and not jobs[key]['completed'] for _,_,key in tasks)
        for arm,shard,key in tasks:
            if key not in jobs and active<contract['max_active_rollout_jobs']:
                if submit(plan,jobs,key,RESOURCE/'evaluate20k.sbatch',['--arm',arm,'--shard',str(shard)]):active+=1
        done=sum(key in jobs and jobs[key]['completed'] for _,_,key in tasks)
        status.update(status='evaluating_locked20k_development',last_checked_utc=now(),completed_shards=done,planned_shards=21);write(BASE/'evaluation_driver.json',status)
        if done==21:
            cpu('v73_native_evaluation.analyze',BASE/'analyze20k_CPU.log')
            write(BASE/'evaluation_GPU_accounting.json',dict(status='completed',utc=now(),jobs=jobs,
                allocated_GPU_seconds=sum(x['accounting']['seconds'] for x in jobs.values()),scope='actual20k deployment and420rollouts; excludes separately recorded16step probes'))
            status.update(status='completed_development_evaluation',ended_utc=now());write(BASE/'evaluation_driver.json',status);return
        time.sleep(30)
    raise TimeoutError('CPU coordinator deadline; existing GPUhandles not restarted')
if __name__=='__main__':
    try:run()
    except Exception:
        write(BASE/'evaluation_driver_failure.json',dict(status='failed',utc=now(),traceback=traceback.format_exc(),no_GPUjob_restarted=True));raise
