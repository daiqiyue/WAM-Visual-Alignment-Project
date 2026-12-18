"""Bounded read-only wait on existing GPU6957373; dispatch one CPU snapshot."""
import argparse
import datetime
import json
import subprocess
import time
from pathlib import Path
from .common import HERE, EV, read
from .records import point


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--seconds',type=int,default=1200);args=parser.parse_args()
    assert 1 <= args.seconds <= 1800
    plan=read(EV/'source_plan.json');job=plan['live_training_GPU'];assert job=='6957373'
    target=EV/'step500_CPU_submission.json';assert not target.exists()
    directory=Path(plan['paths']['v30']);observations=[];end=time.monotonic()+args.seconds;last=None
    while time.monotonic()<end:
        record=dict(checked_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),GPU_job=job)
        try:
            raw=subprocess.check_output(['sacct','-n','-P','-j',job,'--format=JobID,State,ElapsedRaw,ExitCode'],text=True,timeout=20)
            row=next(line.split('|') for line in raw.splitlines() if line.split('|')[0]==job)
            record.update(Slurm_state=row[1],elapsed_seconds=int(row[2]),exit_code=row[3])
            try:
                with (directory/'updates.jsonl').open() as stream:record['actual_complete_logged_updates']=sum(bool(line.strip()) for line in stream)
            except FileNotFoundError:
                record['actual_complete_logged_updates']=None
            try:
                measured=point(directory,500);record['measured500_complete']=True
            except (FileNotFoundError,AssertionError,json.JSONDecodeError):
                record['measured500_complete']=False
            observations.append(record)
            signature=(row[1],(record['actual_complete_logged_updates'] or 0)//100,record['measured500_complete'])
            if signature!=last:print(json.dumps(record),flush=True);last=signature
            if row[1] in ['FAILED','CANCELLED','TIMEOUT','OUT_OF_MEMORY','NODE_FAIL']:
                break
            if record['measured500_complete'] and row[1] in ['RUNNING','COMPLETED']:
                claim=dict(state='claiming_CPU_snapshot_not_completed',GPU_job=job,step=500,
                    observation=record,source_plan_sha256=plan['identity_sha256'],new_GPU_jobs=0,new_rollouts=0)
                with target.open('x') as stream:json.dump(claim,stream,indent=2)
                cpu=subprocess.check_output(['sbatch','--parsable','--job-name=v30-CPU-snapshot-500',str(HERE/'snapshot.sbatch'),'500'],text=True,timeout=30).strip().split(';')[0]
                assert cpu.isdigit()
                claim.update(state='submitted_CPU_snapshot_not_completed',CPU_job=cpu)
                target.write_text(json.dumps(claim,indent=2)+'\n');print(json.dumps(claim),flush=True)
                break
            if row[1]=='COMPLETED' and not record['measured500_complete']:
                record['completed_without_login_visible500']='Re-poll same job; do not treat missing/late visibility as model failure'
        except (subprocess.SubprocessError,OSError,StopIteration) as error:
            record['observation_error_not_terminal']=repr(error);observations.append(record);print(json.dumps(record),flush=True)
        time.sleep(20)
    stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    receipt=EV/f'bounded_wait500_{stamp}.json'
    with receipt.open('x') as stream:json.dump(dict(observations=observations,ended_UTC=stamp,
        GPU_restarted=False,training_source_changed=False,new_rollouts=0),stream,indent=2)
    print('MONITOR_SAVED',str(receipt),flush=True)


if __name__=='__main__':main()
