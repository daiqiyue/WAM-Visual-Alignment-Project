"""Observe one existing GPU job; submit CPU readers only for durable measurements."""
import datetime
import hashlib
import json
from pathlib import Path
import subprocess
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUTPUT = ROOT / 'alignment/v19/outputs/theia5000_attempt0/native_memory_theia_current/seed0'
GPU_JOB = '6907569'
STEPS = [1000, 2000, 2500, 3500]


def current_job_state():
    text = subprocess.check_output(['squeue', '-h', '-j', GPU_JOB, '-o', '%T'], text=True).strip()
    if text:
        return text
    rows = subprocess.check_output(['sacct', '-n', '-P', '-j', GPU_JOB, '--format=JobID,State'], text=True)
    return next(line.split('|')[1] for line in rows.splitlines() if line.split('|')[0] == GPU_JOB)


def main():
    previous = None
    started = time.monotonic()
    while time.monotonic() - started < 4 * 3600:
        try:
            state = current_job_state()
        except (subprocess.SubprocessError, StopIteration):
            print('Transient observation failure; no model job restarted.', flush=True)
            time.sleep(20)
            continue
        rows = []
        for line in (OUTPUT / 'updates.jsonl').read_text().splitlines():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                break
        bucket = len(rows) // 250
        if bucket != previous:
            print(json.dumps(dict(checked_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(), GPU_job=GPU_JOB,
                                  live_state=state, actual_updates=len(rows))), flush=True)
            previous = bucket
        for step in STEPS:
            destination = HERE / f'milestone{step}_submission.json'
            if destination.exists() or len(rows) < step:
                continue
            validation = OUTPUT / f'validation_{step:05d}.json'
            instrumentation = OUTPUT / f'validation{step}_instrumentation.json'
            if not validation.exists() or not instrumentation.exists():
                continue
            try:
                value = json.loads(validation.read_text())
                proof = json.loads(instrumentation.read_text())
            except json.JSONDecodeError:
                continue
            assert value['windows'] == 20 and value['episodes'] == 10
            assert proof['passed'] and proof['RNG_unchanged'] and proof['module_modes_restored']
            record = dict(state='claiming_CPU_analysis', milestone=step, existing_GPU_job=GPU_JOB, observed_GPU_state=state,
                          analysis_code_sha256=hashlib.sha256((HERE / 'milestone.py').read_bytes()).hexdigest(),
                          new_GPU_jobs=0, new_validation_computation=0, new_rollouts=0)
            with destination.open('x') as stream:
                stream.write(json.dumps(record, indent=2) + '\n')
            job = subprocess.check_output(['sbatch', '--parsable', f'--export=ALL,V19_MILESTONE={step}', str(HERE / 'milestone.sbatch')], text=True).strip().split(';')[0]
            assert job.isdigit()
            record.update(state='CPU_analysis_submitted_after_actual_measurement', CPU_job=job,
                          submitted_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat())
            destination.write_text(json.dumps(record, indent=2) + '\n')
            print(json.dumps(record), flush=True)
        if all((HERE / f'milestone{step}_submission.json').exists() for step in STEPS):
            print('All four existing measurements dispatched to CPU; no new GPU or rollout.', flush=True)
            return
        if any(state.startswith(s) for s in ['COMPLETED', 'FAILED', 'CANCELLED', 'TIMEOUT', 'NODE_FAIL', 'OUT_OF_MEMORY', 'PREEMPTED', 'BOOT_FAIL']):
            raise RuntimeError('Observed terminal GPU state before all expected measurements: ' + state)
        time.sleep(20)
    print('Observer interval ended; model and evaluation jobs untouched.', flush=True)


if __name__ == '__main__':
    main()
