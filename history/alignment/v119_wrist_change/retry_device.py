"""Retry the identical diagnostic on a previously working H100 node."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time

from v33.common import now, sha, write


BASE = Path(__file__).resolve().parent


def main():
    path = BASE/'device_failure_recovery.json'
    deadline = time.monotonic() + 3600
    with (BASE/'device_retry.lock').open('a') as file:
        fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = json.loads(path.read_text())
        assert state['locked_plan_sha256'] == sha(BASE/'qualification_plan.json')
        assert state['prior_job'] == '7188629' and not state['model_loaded'] and not state['optimizer_updates']
        assert state['prior_state'].startswith('7188629|FAILED|1:0|')
        if state.get('GPU_retry'):
            print(state['GPU_retry'], flush=True)
            return
        state.update(worker_CPU=os.environ['SLURM_JOB_ID'], worker_step=os.environ['SLURM_STEP_ID'])
        while time.monotonic() < deadline:
            args = ['sbatch', '--parsable', '--nodelist='+state['retry_node'], str(BASE/'QUALIFY_GPU.sbatch')]
            response = subprocess.run(args, capture_output=True, text=True)
            state['utc'] = now()
            if not response.returncode:
                job = response.stdout.strip().split(';')[0]
                assert job.isdecimal()
                state.update(status='retry_submitted_same_plan', GPU_retry=job)
                write(path, state)
                print(job, flush=True)
                return
            state['last_submission_error'] = response.stderr.strip()
            state['retry_count'] = state.get('retry_count', 0) + 1
            if 'QOSMaxSubmitJobPerUserLimit' not in response.stderr:
                state['status'] = 'retry_rejected'
                write(path, state)
                raise RuntimeError(response.stderr)
            state['status'] = 'waiting_for_retry_submission_slot'
            write(path, state)
            time.sleep(30)
        state.update(status='retry_window_ended_no_gpu_submitted', utc=now())
        write(path, state)


if __name__ == '__main__':
    main()
