"""Compare available full clean validation milestones to the locked native control."""
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

from v33.common import now, sha, write

from .production import BASE, checked_plan, read


def matched_report(reference, measured):
    fields = ('index', 'sample', 'episode_index', 'task_index')
    assert len(reference) == len(measured) == 142
    episodes, tasks = defaultdict(list), defaultdict(list)
    windows = []
    for control, aligned in zip(reference, measured, strict=True):
        identity = {key: control[key] for key in fields}
        assert identity == {key: aligned[key] for key in fields}
        action = dict(native=control['action_FM'], aligned=aligned['action_FM'])
        delta = action['aligned'] - action['native']
        windows.append(dict(**identity, **action, delta=delta, affinity=aligned['spatial_affinity_MSE']))
        episodes[identity['episode_index']].append(delta)
        tasks[identity['task_index']].append(windows[-1])
    assert len(episodes) == 71 and len(tasks) == 10
    return dict(native=mean(row['native'] for row in windows), aligned=mean(row['aligned'] for row in windows),
                affinity=mean(row['affinity'] for row in windows), median_window_delta=median(row['delta'] for row in windows),
                windows_worse=sum(row['delta'] > 0 for row in windows),
                episodes_worse=sum(mean(values) > 0 for values in episodes.values()),
                tasks=[dict(task_index=task, windows=len(rows), native=mean(r['native'] for r in rows),
                            aligned=mean(r['aligned'] for r in rows)) for task, rows in sorted(tasks.items())],
                window_records=windows)


def collect(job):
    assert job.isdecimal()
    plan = checked_plan()
    baseline = Path(plan['baseline_result'])
    assert sha(baseline) == plan['baseline_result_sha256']
    native = {v['step']: v for v in read(baseline)['validation_points'] if v['scope'] == 'full'}
    run = BASE / f'RUN_{job}'
    points = []
    for step in (0, *plan['full_validation_steps']):
        current = run / f'validation_full_{step:05d}.json'
        if not current.is_file():
            continue
        original = Path(native[step]['path'])
        assert sha(original) == native[step]['sha256']
        actual = read(current)
        assert actual['scope'] == 'full' and actual['step'] == step
        report = matched_report(read(original)['samples'], actual['samples'])
        assert abs(report['aligned'] - actual['mean_action_loss']) < 1e-12
        assert abs(report['native'] - native[step]['mean_action_loss']) < 1e-12
        points.append(dict(step=step, aligned_source=str(current), aligned_sha256=sha(current),
                           native_source=str(original), native_sha256=native[step]['sha256'], **report))
    assert points and points[0]['step'] == 0 and points[0]['windows_worse'] == 0
    assert all(row['delta'] == 0 for row in points[0]['window_records'])
    return dict(utc=now(), status='measured_validation_only', GPU_job=job, plan_sha256=plan['identity_sha256'],
                windows=142, episodes=71, new_updates=0, new_rollouts=0, points=points)


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('gpu_job')
    result = collect(parser.parse_args().gpu_job)
    write(BASE / 'observed_full_validation.json', result)
    for point in result['points']:
        print(point['step'], point['native'], point['aligned'], point['affinity'], point['windows_worse'],
              point['episodes_worse'], sum(r['aligned'] > r['native'] for r in point['tasks']), flush=True)
