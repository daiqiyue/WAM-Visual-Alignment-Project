"""Durable Slurm CPU host for the unchanged v72/v73 coordinators.

Never restarts a GPU job or a failed coordinator. An interruption preserves
Slurm GPU handles and submission intents for explicit recovery.
"""
import datetime
import fcntl
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import time
import traceback

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
CHILDREN = {}
STOP = False


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def write(path, value):
    tmp = path.with_suffix(path.suffix + f'.partial.{os.getpid()}')
    tmp.write_text(json.dumps(value, indent=2) + '\n')
    tmp.replace(path)


def stopping(signum, frame):
    global STOP
    STOP = True


def main():
    assert os.environ.get('SLURM_JOB_ID') and not os.environ.get('CUDA_VISIBLE_DEVICES')
    lock = (HERE / 'supervisor.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    job = os.environ['SLURM_JOB_ID']
    out = HERE / ('CPU_job_' + job)
    out.mkdir(exist_ok=False)
    state = dict(status='running', utc=now(), job=job, host=socket.gethostname(),
        CPU_only=True, new_training_updates=0, new_scored_rollouts=0,
        scientific_sources_changed=False, GPU_jobs_restarted=False, children={})
    for signum in [signal.SIGTERM, signal.SIGINT]:
        signal.signal(signum, stopping)
    try:
        for name, relative in [
            ('training', 'alignment/v72_native_anchor/drive_main.py'),
            ('evaluation', 'alignment/v73_native_evaluation/resource_h100_v2/drive_evaluation.py'),
        ]:
            old = ROOT / ('alignment/v72_native_anchor/main_driver.json' if name == 'training' else
                'alignment/v73_native_evaluation/evaluation_driver.json')
            if old.exists():
                (out / (name + '_previous_status.json')).write_bytes(old.read_bytes())
            stream = (out / (name + '.log')).open('x')
            child = subprocess.Popen(['python3', '-u', str(ROOT / relative)], cwd=ROOT,
                stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
            CHILDREN[name] = child, stream
            state['children'][name] = dict(pid=child.pid, source=relative, status='running')
        while not STOP:
            for name, (child, _) in CHILDREN.items():
                code = child.poll()
                if code is None:
                    continue
                state['children'][name].update(status='completed' if code == 0 else 'failed', exitcode=code)
                if code:
                    raise RuntimeError(f'CPU coordinator {name} terminal exit {code}; preserve GPU jobs, no automatic retry')
            if all(child.poll() == 0 for child, _ in CHILDREN.values()):
                state['status'] = 'completed'
                break
            state['heartbeat_utc'] = now()
            write(out / 'status.json', state)
            write(HERE / 'latest.json', dict(state, artifact_directory=str(out)))
            time.sleep(15)
        if STOP:
            state['status'] = 'interrupted_CPU_only'
    except Exception:
        state.update(status='failed_CPU_only', traceback=traceback.format_exc())
        raise
    finally:
        for child, stream in CHILDREN.values():
            if child.poll() is None:
                os.killpg(child.pid, signal.SIGTERM)
                try:
                    child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait()
            stream.close()
        state['ended_utc'] = now()
        write(out / 'status.json', state)
        write(HERE / 'latest.json', dict(state, artifact_directory=str(out)))


if __name__ == '__main__':
    main()
