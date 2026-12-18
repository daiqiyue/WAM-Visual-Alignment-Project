"""Resource-only adjustment of registered pending v72 jobs after real timings.

No submissions, cancellations, restarts, source/model edits or step changes.
"""
import datetime
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import time
import traceback

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
ROOT = BASE.parents[1]


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    tmp = path.with_suffix(path.suffix + f'.partial.{os.getpid()}')
    tmp.write_text(json.dumps(value, indent=2) + '\n')
    tmp.replace(path)


def file_sha(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        while chunk := stream.read(8 * 1024 * 1024):
            value.update(chunk)
    return value.hexdigest()


def query(args):
    result = subprocess.run(args, capture_output=True, text=True, timeout=30)
    if result.returncode:
        raise RuntimeError(result.stderr)
    return result.stdout


def main():
    assert os.environ.get('SLURM_JOB_ID') and not os.environ.get('CUDA_VISIBLE_DEVICES')
    lock = (HERE / 'monitor.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    policy = read(HERE / 'policy.json')
    for relative, expected in policy['sources'].items():
        assert file_sha(ROOT / relative) == expected, relative
    plan = read(BASE / 'main_execution_plan.json')
    assert plan['identity_sha256'] == policy['main_plan_sha256']
    started = time.monotonic()
    while time.monotonic() - started < 17.8 * 3600:
        status = dict(status='running', utc=now(), CPU_job=os.environ['SLURM_JOB_ID'],
            GPU_jobs_submitted=0, GPU_jobs_restarted=0, scientific_sources_changed=False)
        proofs = [BASE / f'{arm}_2500_verified.json' for arm in plan['main_arms']]
        if not all(p.exists() for p in proofs):
            status['status'] = 'waiting_all_three_first_segment_CPU_verified'
            write(HERE / 'status.json', status)
            time.sleep(30)
            continue
        measured = [read(p) for p in proofs]
        assert all(p['status'] == 'completed' and p['main_plan_sha256'] == plan['identity_sha256'] for p in measured)
        worst_seconds = max(p['allocated_GPU_seconds'] for p in measured)
        forecast = 1.5 * worst_seconds + 600
        hours = max(3, math.ceil(forecast / 3600))
        status.update(first_segment_worst_allocated_seconds=worst_seconds,
            next_segment_conservative_seconds=forecast, proposed_wall_hours=hours)
        if hours >= 5:
            status['status'] = 'original_five_hour_reservation_retained_forecast_not_shorter'
            write(HERE / 'status.json', status)
            time.sleep(30)
            continue
        jobs = read(BASE / 'jobs.json')
        try:
            for key, job in jobs.items():
                parts = key.split('_')
                if len(parts) != 4 or parts[0] != 'main' or parts[-1] != 'GPU':
                    continue
                arm, target = parts[1], int(parts[2])
                if target <= 2500:
                    continue
                if (BASE / f'{arm}_{target}_verified.json').exists():
                    continue
                assert arm in plan['main_arms'] and target in plan['targets']
                previous = plan['targets'][plan['targets'].index(target)-1]
                review = BASE / f'stage_{previous}_review.json'
                assert review.exists() and read(review)['gate_passed'] and read(review)['OOD_results_used'] is False
                raw = query(['scontrol', 'show', 'job', '-o', str(job)])
                fields = dict(t.split('=', 1) for t in raw.split() if '=' in t)
                assert fields['JobName'] == f'v72-na-{arm}-{target}'
                assert fields['Account'] == 'ece' and fields['Partition'] == 'coe-gpu' and fields['QOS'] == 'coe-ice'
                assert fields['Command'] == str(BASE / 'main.sbatch')
                if fields['JobState'] != 'PENDING' or fields['TimeLimit'] != '05:00:00':
                    continue
                limit = f'{hours:02d}:00:00'
                result = subprocess.run(['scontrol', 'update', f'JobId={job}', 'TimeLimit='+limit],
                    capture_output=True, text=True, timeout=30)
                after = query(['scontrol', 'show', 'job', '-o', str(job)])
                record = dict(utc=now(), job=job, arm=arm, target=target, before=raw, after=after,
                    returncode=result.returncode, stderr=result.stderr, forecast_seconds=forecast,
                    training_updates_unchanged=True, source_plan_sha256=plan['identity_sha256'])
                with (HERE / 'adjustments.jsonl').open('a') as stream:
                    stream.write(json.dumps(record) + '\n')
                assert result.returncode == 0 and 'TimeLimit='+limit in after
        except (subprocess.TimeoutExpired, RuntimeError) as error:
            status.update(status='scheduler_observation_retry_no_GPU_restart', error=str(error))
        if (BASE / 'main_all_verified.json').exists():
            status['status'] = 'completed_main_training_resource_monitor'
            write(HERE / 'status.json', status)
            return
        write(HERE / 'status.json', status)
        time.sleep(30)
    write(HERE / 'status.json', dict(status='CPU_monitor_deadline_no_GPU_jobs_changed', utc=now()))


if __name__ == '__main__':
    try:
        main()
    except Exception:
        write(HERE / 'failure.json', dict(status='failed_CPU_resource_only', utc=now(), traceback=traceback.format_exc(), GPU_jobs_restarted=0))
        raise
