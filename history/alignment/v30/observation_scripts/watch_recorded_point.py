"""Wait for an existing locked validation point; launch its CPU analysis once."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from v30.monitoring1.common import HERE, EV, gate
from v30.monitoring1.records import point


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--step',type=int,required=True)
    parser.add_argument('--seconds',type=int,default=1200)
    args=parser.parse_args()
    assert 1<=args.seconds<=1800 and 'torch' not in sys.modules
    plan,_,_=gate();assert args.step in plan['allowed_steps']
    job=plan['live_training_GPU'];assert job=='6957373'
    target=EV/f'step{args.step}_CPU_submission.json';assert not target.exists()
    directory=Path(plan['paths']['v30'])
    stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    claim=EV/f'active_observation{args.step}_{stamp}.json'
    source=Path(__file__)
    identity=dict(step=args.step,GPU_job=job,observer_PID=os.getpid(),
        source=str(source),source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        monitoring_contract_sha256=plan['identity_sha256'],started_UTC=stamp,
        operation='Read-only poll existing job and recorded files; dispatch CPU only',
        new_GPU_jobs=0,new_rollouts=0)
    with claim.open('x') as stream:json.dump(identity,stream,indent=2)
    observations=[];end=time.monotonic()+args.seconds;last=None;conclusion='observation_deadline_not_model_terminal'
    while time.monotonic()<end:
        record=dict(checked_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),GPU_job=job)
        try:
            raw=subprocess.check_output(['sacct','-n','-P','-j',job,'--format=JobID,State,ElapsedRaw,ExitCode'],text=True,timeout=20)
            row=next(line.split('|') for line in raw.splitlines() if line.split('|')[0]==job)
            record.update(Slurm_state=row[1],elapsed_seconds=int(row[2]),exit_code=row[3])
            try:
                with (directory/'updates.jsonl').open() as stream:record['actual_logged_updates']=sum(bool(s.strip()) for s in stream)
            except FileNotFoundError:
                record['actual_logged_updates']=None
            try:
                point(directory,args.step);record['measured_point_complete']=True
            except (FileNotFoundError,AssertionError,json.JSONDecodeError):
                record['measured_point_complete']=False
            observations.append(record)
            signature=(row[1],(record['actual_logged_updates'] or 0)//100,record['measured_point_complete'])
            if signature!=last:print(json.dumps(record),flush=True);last=signature
            if row[1] in ['FAILED','CANCELLED','TIMEOUT','OUT_OF_MEMORY','NODE_FAIL']:
                conclusion='actual_training_job_terminal_failure_no_restart';break
            if record['measured_point_complete'] and row[1] in ['RUNNING','COMPLETED']:
                result=dict(state='claiming_CPU_snapshot_not_completed',step=args.step,GPU_job=job,
                    observation=record,source_plan_sha256=plan['identity_sha256'],observer=identity,
                    new_GPU_jobs=0,new_rollouts=0)
                with target.open('x') as stream:json.dump(result,stream,indent=2)
                cpu=subprocess.check_output(['sbatch','--parsable',f'--job-name=v30-CPU-snapshot-{args.step}',
                    str(HERE/'snapshot.sbatch'),str(args.step)],text=True,timeout=30).strip().split(';')[0]
                assert cpu.isdigit()
                result.update(state='submitted_CPU_snapshot_not_completed',CPU_job=cpu)
                target.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)
                conclusion='CPU_snapshot_submitted_not_completed';break
        except (subprocess.SubprocessError,OSError,StopIteration) as error:
            record['observation_error_not_terminal']=repr(error);observations.append(record)
            print(json.dumps(record),flush=True)
        time.sleep(20)
    receipt=EV/f'bounded_wait{args.step}_{stamp}.json'
    with receipt.open('x') as stream:json.dump(dict(identity=identity,observations=observations,
        conclusion=conclusion,GPU_restarted=False,training_source_changed=False,
        ended_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat()),stream,indent=2)
    print('MONITOR_SAVED',str(receipt),flush=True)


if __name__=='__main__':main()
