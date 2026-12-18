"""Lightweight CPU coordinator: actual terminal GPU -> CPU audit -> next stage.

No torch/model imports here. No other project jobs are modified. A failed
scientific/source/restore gate stops continuation rather than silently retrying.
"""
import datetime,fcntl,hashlib,json,os,pathlib,subprocess,time,traceback

ROOT=pathlib.Path(__file__).resolve().parents[2]
BASE=pathlib.Path(__file__).resolve().parent

def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def sha(path):return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(pathlib.Path(path).read_text())
def write(path,value):
    path=pathlib.Path(path);tmp=path.with_suffix(path.suffix+f'.partial.{os.getpid()}')
    tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(path)

def cpu_env():
    return dict(os.environ,CUDA_VISIBLE_DEVICES='',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',OMP_NUM_THREADS='1',
        PYTHONPATH=':'.join(str(ROOT/p) for p in ['alignment','alignment/scripts','alignment/env_overlay','phase1','phase1/scripts']))

def command(args):
    for attempt in range(5):
        try:
            p=subprocess.run(args,cwd=ROOT,text=True,capture_output=True,timeout=90)
            if p.returncode:raise RuntimeError(p.stderr)
            return p.stdout
        except (subprocess.TimeoutExpired,RuntimeError) as error:
            with (BASE/'scheduler_observation_retries.jsonl').open('a') as out:
                out.write(json.dumps(dict(utc=now(),args=args,attempt=attempt+1,error=str(error),GPU_job_not_restarted=True))+'\n')
            if attempt==4:raise RuntimeError(f'Scheduler observation unavailable, not a GPUterminal claim: {args}') from error
            time.sleep(10)

def check_plan(p):
    own=hashlib.sha256(json.dumps({k:v for k,v in p.items() if k!='identity_sha256'},sort_keys=True,separators=(',',':')).encode()).hexdigest()
    assert own==p['identity_sha256']
    for f,h in p['sources'].items():assert sha(ROOT/f)==h,f

def terminal(job):
    text=command(['sacct','-X','-n','-P','-j',str(job),'-o','JobIDRaw,State,ExitCode'])
    row=next((s.split('|') for s in text.splitlines() if s.split('|')[0]==str(job)),None)
    if row is None:return None
    if row[1] in ('PENDING','RUNNING','CONFIGURING','COMPLETING','SUSPENDED'):return None
    assert row[1:3]==['COMPLETED','0:0'],f'GPUjob {job} is terminal without successful completion: {row}'
    return row

def submit(p,arm,target,jobs):
    check_plan(p)
    key=f'main_{arm}_{target}_GPU';name=f'v72-na-{arm}-{target}'
    queue=command(['squeue','-u','researcher','-h','-o','%i|%j|%q'])
    rows=[s.split('|') for s in queue.splitlines() if s.strip()]
    assert not any(r[1]==name for r in rows),'Ambiguous existing submission: stop, do not duplicate'
    if sum(r[2]=='coe-ice' for r in rows)>=50:return False
    intent=BASE/f'submission_intent_{arm}_{target}.json'
    assert not intent.exists(),'Previous submission intent without receipt: audit scheduler before retry'
    write(intent,dict(utc=now(),arm=arm,target=target,name=name,main_plan_sha256=p['identity_sha256']))
    excluded=read(ROOT/'alignment/v71_csa_evaluation/evaluation_plan.json')['excluded_GPU_nodes']
    env={k:v for k,v in os.environ.items() if k!='CUDA_VISIBLE_DEVICES'}
    result=subprocess.run(['sbatch','--parsable','--job-name='+name,'--exclude='+excluded,
        '--comment=v72main:'+p['identity_sha256'][:16]+':'+arm+':'+str(target),
        str(BASE/'main.sbatch'),'--arm',arm,'--target',str(target)],cwd=ROOT,env=env,text=True,capture_output=True)
    receipt=dict(utc=now(),returncode=result.returncode,stdout=result.stdout,stderr=result.stderr,arm=arm,target=target)
    with (BASE/'main_submission_attempts.jsonl').open('a') as f:f.write(json.dumps(receipt)+'\n')
    if result.returncode:
        if 'QOSMaxSubmitJob' in result.stderr:
            intent.unlink() # explicit non-admission; there is no GPUjob to repeat.
            return False
        raise RuntimeError('Main submission rejected: '+result.stderr)
    job=int(result.stdout.strip().split(';')[0]);jobs[key]=job
    write(BASE/'jobs.json',jobs);write(intent,dict(**read(intent),GPU_job=job,receipt=result.stdout.strip()))
    print('Submitted actual main job',arm,target,job,flush=True)
    return True

def run():
    lock=(BASE/'main_driver.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    p=read(BASE/'main_execution_plan.json');check_plan(p)
    status=dict(status='running',utc=now(),pid=os.getpid(),main_plan_sha256=p['identity_sha256'],
        total_updates_per_arm=20000,CPU_only_driver=True,new_rollouts=0)
    write(BASE/'main_driver.json',status)
    started=time.monotonic()
    while time.monotonic()-started<14*86400:
        jobs=read(BASE/'jobs.json');stage=None
        for target in p['targets']:
            complete=all((BASE/f'{arm}_{target}_verified.json').exists() for arm in p['main_arms'])
            review_path=BASE/f'stage_{target}_review.json'
            if complete and review_path.exists():
                if not read(review_path)['gate_passed']:
                    status.update(status='review_required_validation_degradation',stage=target,ended_utc=now());write(BASE/'main_driver.json',status);return
                continue
            stage=target;break
        if stage is None:
            write(BASE/'main_all_verified.json',dict(status='completed',utc=now(),main_plan_sha256=p['identity_sha256'],
                arms=p['main_arms'],targets=p['targets'],policy_updates_per_arm=20000,
                evaluation='not run by this training coordinator; separate deployment and prelocked evaluation required'))
            status.update(status='completed_training_only',ended_utc=now(),evaluation='not run');write(BASE/'main_driver.json',status);return
        progress={}
        for arm in p['main_arms']:
            verified=BASE/f'{arm}_{stage}_verified.json'
            if verified.exists():
                assert read(verified)['main_plan_sha256']==p['identity_sha256'];progress[arm]='CPU_verified';continue
            key=f'main_{arm}_{stage}_GPU'
            if key not in jobs:
                submit(p,arm,stage,jobs);progress[arm]='submitted' if key in jobs else 'waiting_for_submit_slot';continue
            job=jobs[key]
            if terminal(job):
                logfile=BASE/f'CPU_verify_{arm}_{stage}.log'
                with logfile.open('x') as out:
                    result=subprocess.run([str(ROOT/'phase1/envs/models/bin/python'),'-u','-m','v72_native_anchor.verify_main',
                        '--arm',arm,'--target',str(stage)],cwd=ROOT,env=cpu_env(),stdout=out,stderr=subprocess.STDOUT)
                assert result.returncode==0,f'CPU verification failed for {arm} {stage}; inspect {logfile}; no automatic restart'
                progress[arm]='CPU_verified'
            else:progress[arm]=f'GPUjob{job}_live'
        if all((BASE/f'{arm}_{stage}_verified.json').exists() for arm in p['main_arms']):
            values={arm:read(BASE/f'{arm}_{stage}_verified.json')['points'][-1]['mean_action_loss'] for arm in p['main_arms']}
            review=dict(utc=now(),stage=stage,validation_action=values,OOD_results_used=False,gate_passed=True)
            if 'none' in values:
                if any(v>p['action_validation_halt_ratio_to_matched_none']*values['none'] for a,v in values.items() if a!='none'):review['gate_passed']=False
                first=read(BASE/'main_outputs'/f'none_to{p["targets"][0]:05d}_attempt0/validation_00000.json')['mean_action_loss']
                if values['none']>p['catastrophic_halt_ratio_to_initial_none']*first:review['gate_passed']=False
            write(BASE/f'stage_{stage}_review.json',review)
            if not review['gate_passed']:
                status.update(status='review_required_validation_degradation',stage=stage,ended_utc=now());write(BASE/'main_driver.json',status);return
        status.update(last_checked_utc=now(),current_stage=stage,progress=progress);write(BASE/'main_driver.json',status)
        time.sleep(30)
    raise TimeoutError('Coordinator deadline; inspect existing handles before resuming; do not restart GPUjobs')

if __name__=='__main__':
    try:run()
    except Exception:
        write(BASE/'main_driver_failure.json',dict(status='failed',utc=now(),traceback=traceback.format_exc(),no_GPUjob_restarted=True));raise
