"""Summarize every fixed diagnostic window and preserve paired raw measurements."""
import csv
import json
import os
from pathlib import Path
import statistics
import subprocess

os.environ.setdefault('MPLCONFIGDIR', '/tmp/researcher_v34_gradient_matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from .common import ASSETS, BASE, digest, now, sha, write
from .safe_storage import storage_check

DIRECTORY = BASE / 'gradient_diagnostic'
OBJECTIVES = ['patch', 'auxiliary', 'alignment_sum', 'video', 'all_non_action']
GROUPS = ['video_LoRA', 'reader', 'action_LoRA', 'projector']


def distribution(values):
    present = [value for value in values if value is not None]
    return dict(available=len(present), unavailable=len(values) - len(present),
        median=statistics.median(present) if present else None,
        mean=statistics.mean(present) if present else None,
        minimum=min(present) if present else None, maximum=max(present) if present else None,
        negative=sum(value < 0 for value in present), positive=sum(value > 0 for value in present))


def main():
    jobs = json.loads((DIRECTORY / 'jobs.json').read_text())
    rows = []
    sources = []
    for arm, attempt in [('patch', 1), ('cross_view', 0)]:
        out = DIRECTORY / 'outputs' / arm / f'attempt{attempt}'
        status = json.loads((out / 'status.json').read_text())
        assert status['status'] == 'completed' and status['observations'] == 40, status
        assert status['optimizer_updates'] == 0 and status['rollouts'] == 0
        assert int(status['job_id']) == jobs[arm]
        assert all(check['trainable_parameters_unchanged'] and check['checkpoint_file_unchanged']
                   for check in status['parameter_checks'])
        plan = json.loads((out / 'plan.json').read_text())
        assert plan['identity_sha256'] == digest({key: value for key, value in plan.items() if key != 'identity_sha256'})
        assert status['plan_sha256'] == plan['identity_sha256']
        current = [json.loads(line) for line in (out / 'observations.jsonl').read_text().splitlines()]
        assert [(row['step'], row['index']) for row in current] == [
            (step, index) for step in [2000, 5000] for index in plan['training_indices']]
        for row in current:
            spec = plan['training_specs'][plan['training_indices'].index(row['index'])]
            assert row['arm'] == arm and row['episode_index'] == spec['episode_index']
            assert row['task_index'] == spec['task_index']
            assert row['patch_weight'] == .1
            for group in GROUPS:
                for objective in OBJECTIVES:
                    for metric in row['parameter_gradients'][group][objective].values():
                        assert metric is None or np.isfinite(metric)
        rows.extend(current)
        sources.append(dict(arm=arm, attempt=attempt, job=jobs[arm], output=str(out),
            observations_sha256=sha(out / 'observations.jsonl'), status_sha256=sha(out / 'status.json'),
            plan_sha256=plan['identity_sha256']))
    reference = {(row['step'], row['index']): row['sample'] for row in rows if row['arm'] == 'patch'}
    assert all(reference[row['step'], row['index']] == row['sample'] for row in rows)
    job_ids = [jobs['patch'], jobs['cross_view']] + [item['job'] for item in jobs.get('failed_attempts', [])]
    raw = subprocess.check_output(['sacct', '-j', ','.join(map(str, job_ids)), '-n', '-P',
        '--format=JobIDRaw,State,ElapsedRaw,ExitCode'], text=True)
    allocations = {}
    for line in raw.splitlines():
        job, state, seconds, exit_code = line.split('|')[:4]
        if job.isdigit():
            allocations[int(job)] = dict(state=state, seconds=int(seconds), exit_code=exit_code)
    for arm in ['patch', 'cross_view']:
        assert allocations[jobs[arm]]['state'] == 'COMPLETED'
    storage_check(10_000_000)
    output = ASSETS / 'gradient_diagnostic'
    output.mkdir(parents=True, exist_ok=True)
    alias = DIRECTORY / 'results'
    if not alias.exists():
        alias.symlink_to(output, target_is_directory=True)
    flattened = []
    aggregates = []
    for arm in ['patch', 'cross_view']:
        for step in [2000, 5000]:
            selected = [row for row in rows if row['arm'] == arm and row['step'] == step]
            assert len(selected) == 20
            for group in GROUPS:
                for objective in OBJECTIVES:
                    measurements = [row['parameter_gradients'][group][objective] for row in selected]
                    aggregates.append(dict(arm=arm, step=step, group=group, objective=objective,
                        norm_ratio=distribution([value['norm_ratio'] for value in measurements]),
                        cosine=distribution([value['cosine'] for value in measurements])))
                    for row, measured in zip(selected, measurements):
                        flattened.append(dict(arm=arm, step=step, index=row['index'], sample=row['sample'],
                            episode_index=row['episode_index'], task_index=row['task_index'],
                            group=group, objective=objective, **measured))
    with (output / 'parameter_gradients.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(flattened[0]))
        writer.writeheader()
        writer.writerows(flattened)
    legacy = [dict(index=row['index'], sample=row['sample'], action=row['losses']['action'],
                   patch=row['losses']['patch'], **row['legacy_reference_comparison'])
              for row in rows if row.get('legacy_reference_comparison') is not None]
    assert len(legacy) == 20
    with (output / 'historical_reference_differences.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(legacy[0]))
        writer.writeheader()
        writer.writerows(legacy)
    legacy_summary = {metric: distribution([abs(row[metric]) for row in legacy])
                      for metric in ['action_difference', 'patch_difference', 'H17_cosine_difference']}
    legacy_summary['maximum_action_relative_difference'] = max(
        abs(row['action_difference']) / abs(row['action_reference']) for row in legacy)
    legacy_summary['maximum_patch_relative_difference'] = max(
        abs(row['patch_difference']) / abs(row['patch_reference']) for row in legacy)
    figure, axes = plt.subplots(2, 2, figsize=(10, 6), layout='constrained')
    labels = ['Theia 2k', 'Theia 5k', 'Cross-view 2k', 'Cross-view 5k']
    pairs = [(arm, step) for arm in ['patch', 'cross_view'] for step in [2000, 5000]]
    for row_index, group in enumerate(['video_LoRA', 'reader']):
        for column, metric in enumerate(['norm_ratio', 'cosine']):
            axis = axes[row_index, column]
            for x, (arm, step) in enumerate(pairs):
                values = [row['parameter_gradients'][group]['alignment_sum'][metric] for row in rows
                          if row['arm'] == arm and row['step'] == step]
                present = [value for value in values if value is not None]
                color = '#64748b' if arm == 'patch' else '#0d9488'
                if present:
                    axis.scatter(x + np.linspace(-.15, .15, len(present)), present, s=12, alpha=.55, color=color)
                    axis.plot([x-.23, x+.23], [statistics.median(present)] * 2, color=color, linewidth=2)
                else:
                    axis.text(x, .15, 'Undefined', ha='center', fontsize=8)
            axis.set_xticks(range(4), labels, fontsize=8)
            axis.set_xlim(-.5, 3.5)
            axis.set_title(group.replace('_', ' ') + ' · ' + ('alignment / action norm' if column == 0 else 'alignment–action cosine'), fontsize=10)
            axis.spines[['top', 'right']].set_visible(False)
            axis.axhline(1 if column == 0 else 0, linewidth=.7, color='#aaaaaa', linestyle='--')
            if column == 1:
                axis.set_ylim(-1.05, 1.05)
    figure.suptitle('20 fixed clean training windows per checkpoint\nRaw gradients before clipping and AdamW · horizontal marks show medians', fontsize=11)
    for extension in ['png', 'pdf']:
        figure.savefig(output / f'gradient_comparison.{extension}', dpi=170)
    plt.close(figure)
    summary = dict(status='completed', utc=now(), observations=len(rows), unique_training_windows=20,
        unique_training_episodes=20, optimizer_updates=0, rollouts=0, sources=sources,
        allocations=allocations, allocated_gpu_hours_including_failed_attempts=sum(
            row['seconds'] for row in allocations.values()) / 3600,
        measurements=aggregates, historical_reference_differences=legacy_summary,
        reference_discrepancy_cause='unresolved; inspect numeric differences and execution contracts',
        interpretation_scope='Local raw gradients on fixed calibration training windows; does not establish OOD control effects')
    write(output / 'summary.json', summary)
    write(output / 'artifact_hashes.json', {path.name: sha(path) for path in sorted(output.iterdir())
                                           if path.name != 'artifact_hashes.json'})
    print(json.dumps(dict(status='completed', observations=len(rows), historical_reference_differences=legacy_summary,
        allocated_gpu_hours_including_failed_attempts=summary['allocated_gpu_hours_including_failed_attempts']), indent=2))


if __name__ == '__main__':
    main()
