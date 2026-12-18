"""CPU observer of one existing Slurm handle; never launches/restarts experiments."""
import argparse
import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--job',required=True)
    parser.add_argument('--interval',type=int,default=45)
    parser.add_argument('--duration',type=int,default=5400)
    args=parser.parse_args()
    assert args.job.isdigit() and 1<=args.interval<=45
    assert 'torch' not in sys.modules
    here=Path(__file__).resolve().parent
    timestamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    log=here/f'watch_GPU{args.job}_{timestamp}.jsonl'
    started=time.monotonic()
    terminal={'COMPLETED','FAILED','TIMEOUT','CANCELLED','OUT_OF_MEMORY','NODE_FAIL','PREEMPTED','BOOT_FAIL'}
    while time.monotonic()-started<args.duration:
        row=dict(UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),GPU_job=args.job,
                 observer='CPU only; no experiment submission, cancellation or restart',observation_log=str(log))
        try:
            raw=subprocess.check_output(['sacct','-n','-P','-j',args.job,
                '--format=JobID,State,ElapsedRaw,ExitCode'],text=True,timeout=20)
            fields=next(v.split('|') for v in raw.splitlines() if v.split('|')[0]==args.job)
            row.update(GPU_state=fields[1],GPU_elapsed_seconds=int(fields[2]),exit_code=fields[3])
            # Refresh mutable documentation only. Scientific sources/results stay read-only.
            environment=dict(os.environ,PYTHONPATH=str(here.parents[1]),CUDA_VISIBLE_DEVICES='')
            subprocess.run([sys.executable,'-m','v22.monitoring.update_state'],env=environment,
                           check=True,stdout=subprocess.DEVNULL,timeout=20)
            state=json.loads((here.parent/'current_state.json').read_text())
            row.update(actual_updates=state['actual_full5000_updates'],
                full5000_CPU_admitted=state['full5000_completed_admitted'],
                new_rollouts_completed=state['actual_new_closed_loop_completed_trials'])
            path=here.parent/'outputs/action_gradient_weighted5000_attempt0/native_official_memory/seed0/validation_curve.jsonl'
            text=path.read_text();lines=text.splitlines() if text.endswith('\n') else text.splitlines()[:-1]
            row['validation_steps']=[json.loads(v)['step'] for v in lines]
        except (subprocess.SubprocessError,StopIteration,ValueError,OSError) as error:
            # A failed/late observation is not evidence that training stopped.
            row.update(observation_error=type(error).__name__+': '+str(error),
                       training_terminal_inferred_from_observation_error=False)
        with log.open('a') as stream:stream.write(json.dumps(row)+'\n')
        print(json.dumps(row),flush=True)
        actual_state=row.get('GPU_state','')
        if actual_state and actual_state.split()[0] in terminal:
            print(json.dumps(dict(observer_exit='actual_GPU_terminal_observed',GPU_job=args.job,
                GPU_state=row['GPU_state'],model_admission='must still inspect actual CPU proof',
                no_restart=True)),flush=True)
            return
        time.sleep(args.interval)
    print(json.dumps(dict(observer_exit='observation_duration_expired_not_training_terminal',
                         GPU_job=args.job,next='Re-poll SAME handle; never restart because this observer expired')),flush=True)


if __name__=='__main__':main()
