"""Lightweight login-side file/job watcher; only submits CPU presentation jobs."""
import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
HERE=Path(__file__).resolve().parent
BASE=HERE.parents[1]
ROOT=BASE.parents[1]
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    assert os.environ.get('SLURM_JOB_ID') and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    plan=read(BASE/'training_plan.json');own=read(HERE/'dispatch_plan_revision2.json')
    assert sha(__file__)==own['watch_source_sha256'] and sha(HERE/'plan.json')==own['analysis_plan_sha256']
    assert own['training_plan_sha256']==plan['identity_sha256']
    for name,value in plan['sources'].items():assert sha(ROOT/name)==value,name
    proof=HERE/'watch_process_revision2.json';assert not proof.exists()
    proof.write_text(json.dumps(dict(pid=os.getpid(),CPU_job=os.environ['SLURM_JOB_ID'],state='running',created_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),scope='CPU-only presentation dispatch; no GPU/model/rollout submission'),indent=2)+'\n')
    source=read(BASE/'training_jobs/after_preflight.json')['jobs']
    gpujobs=[source[f'seed{seed}'][mode]['GPU'] for seed in [1,2] for mode in plan['modes']]
    pending=set(own['fixed_steps']);started=time.monotonic();last_notice=0
    try:
        while pending:
            for step in sorted(pending):
                target=HERE/f'job_{step:05d}.json'
                if target.exists():
                    assert read(target)['CPU_job'].isdigit();pending.remove(step);continue
                ready=True
                for seed in [1,2]:
                    for mode in plan['modes']:
                        out=BASE/'outputs'/plan['labels']['full']/mode/f'seed{seed}'
                        ready=ready and (out/f'step_{step:05d}_locked.pt').is_file() and (out/f'validation_{step:05d}.json').is_file()
                        if ready:ready=read(out/'status.json')['updates_completed']>=step
                if not ready:continue
                record=dict(state='claiming_CPU_submission',through=step,plan_sha256=plan['identity_sha256'],CPU_job=None,created_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat())
                with target.open('x') as f:f.write(json.dumps(record,indent=2)+'\n')
                job=subprocess.check_output(['sbatch','--parsable',f'--job-name=v17-CPU-actual{step}-seeds',f'--export=ALL,V17_THROUGH={step}',str(HERE/'analyze.sbatch')],text=True).strip().split(';')[0]
                assert job.isdigit();record.update(state='submitted_not_completed',CPU_job=job);target.write_text(json.dumps(record,indent=2)+'\n')
                print(json.dumps(record),flush=True);pending.remove(step)
            if pending and time.monotonic()-last_notice>55:
                raw=subprocess.check_output(['sacct','-j',','.join(gpujobs),'-X','-n','-P','--format=JobID,State,ElapsedRaw'],text=True,timeout=30)
                statuses=[line.split('|') for line in raw.splitlines() if line.split('|')[0] in gpujobs]
                assert len(statuses)==4,raw
                print(json.dumps(dict(watched_live_GPU_jobs=statuses,pending_CPU_milestones=sorted(pending))),flush=True);last_notice=time.monotonic()
                failures=[s for s in statuses if s[1] not in ['RUNNING','COMPLETING','COMPLETED']]
                if failures:raise RuntimeError('Inspect authoritative job state; no automatic restart: '+str(failures))
                if all(s[1]=='COMPLETED' for s in statuses) and pending:raise RuntimeError('All GPU jobs terminal but required milestone evidence missing')
            if time.monotonic()-started>16200:raise TimeoutError('Observation limit only; re-poll the same GPU handles, never assume training stopped')
            if pending:time.sleep(20)
        value=read(proof);value.update(state='completed_all_fixed_CPU_dispatches',completed_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat());proof.write_text(json.dumps(value,indent=2)+'\n')
    except Exception as error:
        value=read(proof);value.update(state='watcher_failed_not_model_outcome',error=repr(error));proof.write_text(json.dumps(value,indent=2)+'\n');raise
if __name__=='__main__':main()
