"""Verify every locked rollout, then produce descriptive tables and curves."""
import csv
import json
from collections import Counter
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .common import ASSETS, BASE, ROOT, load_plan, sha, storage_check, write

ARMS = ['baseline', 'patch', 'relation', 'cross_view', 'temporal_stage']
LABELS = ['No alignment', 'Theia patch', 'Patch relations', 'Cross-view', 'Temporal stages']
CATEGORIES = ['Clean', 'Light Conditions', 'Background Textures', 'Sensor Noise']
SHORT = ['Clean', 'Lighting', 'Background', 'Sensor noise']


def csv_file(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def train_directory(arm):
    if arm == 'baseline':
        return ROOT / 'alignment/v7/outputs/full_data2000_attempt0/warm_baseline/seed0'
    if arm == 'patch':
        return ROOT / 'alignment/v10/outputs/H17_full2000_attempt0/warm_theia/seed0'
    attempt = 1 if arm == 'cross_view' else 0
    return BASE / 'outputs' / f'{arm}_full_attempt{attempt}' / 'warm_theia/seed0'


def main():
    plan = load_plan()
    models = json.loads((BASE / 'evaluation_models.json').read_text())['models']
    for arm in ARMS:
        assert models[arm]['step'] == 2000 and sha(models[arm]['checkpoint']) == models[arm]['sha256']
    report_directory = ASSETS / 'report'
    report_directory.mkdir(exist_ok=True)
    link = BASE / 'results'
    if not link.exists():
        link.symlink_to(report_directory, target_is_directory=True)
    rows = []
    execution = {}
    for arm in ARMS:
        latency = []
        peak = []
        total_chunks = 0
        for shard in range(7):
            status = json.loads((BASE / 'evaluation' / arm / f'shard{shard}/status.json').read_text())
            assert status['status'] == 'completed' and status['completed_trials'] == 20
            latency.extend(status['chunk_latency_seconds'])
            peak.append(status['peak_torch_allocated_bytes'])
        execution[arm] = dict(chunk_latency_median_seconds=float(np.median(latency)),
                             chunk_latency_p95_seconds=float(np.percentile(latency, 95)),
                             torch_peak_allocated_GiB=max(peak) / 2**30,
                             action_chunks=len(latency), online_teacher=False)
        for case in plan['evaluation']['cases']:
            directory = ASSETS / 'rollouts' / arm / case['suite'] / case['case_id']
            metadata = json.loads((directory / 'metadata.json').read_text())
            assert metadata['v33_completed'] and metadata['status'] == 'completed'
            assert metadata['checkpoint_sha256'] == models[arm]['sha256']
            assert metadata['protocol_sha256'] == plan['identity_sha256']
            assert metadata['reset_and_all_chunk_seeds_verified']
            assert json.loads((directory / 'canonical_start_guard.json').read_text())['passed']
            assert json.loads((directory / 'raw_initial_state_guard.json').read_text())['passed']
            actions = np.load(directory / 'actions.npy', allow_pickle=False)
            assert len(actions) == metadata['steps'] and np.isfinite(actions).all()
            assert list(directory.glob('*.mp4')), directory
            total_chunks += (metadata['steps'] + 7) // 8
            rows.append(dict(arm=arm, case_id=case['case_id'], task_index=case['task_index'],
                base_task_name=case['spec']['base_task_name'], category=case['category'], suite=case['suite'],
                variant=case['spec'].get('name', case['spec']['base_task_name']),
                init_state_id=case['spec']['init_state_id'], policy_seed=case['spec']['policy_seed'],
                success=int(metadata['success']), steps=metadata['steps'],
                termination=metadata.get('termination_reason', 'unavailable'),
                metadata=str(directory / 'metadata.json'), checkpoint_sha256=models[arm]['sha256'],
                protocol_sha256=plan['identity_sha256'], source='v33 fixed 140-case subset'))
        execution[arm].update(total_executed_chunks=total_chunks,
                              latency_measurements_available=len(latency),
                              timing_covers_all_chunks=len(latency) == total_chunks)
    assert len(rows) == 700 and len({(row['arm'], row['case_id']) for row in rows}) == 700
    csv_file(report_directory / 'rollouts.csv', rows)
    totals = []
    per_task = []
    for arm in ARMS:
        for category in CATEGORIES + ['OOD']:
            selected = [row for row in rows if row['arm'] == arm and
                        (row['category'] == category or (category == 'OOD' and row['suite'] != 'clean'))]
            totals.append(dict(arm=arm, category=category, successes=sum(row['success'] for row in selected),
                               trials=len(selected), percent=100 * np.mean([row['success'] for row in selected])))
            for task in range(10):
                subset = [row for row in selected if row['task_index'] == task]
                per_task.append(dict(arm=arm, category=category, task_index=task,
                    successes=sum(row['success'] for row in subset), trials=len(subset)))
    csv_file(report_directory / 'success_rates.csv', totals)
    csv_file(report_directory / 'success_by_task.csv', per_task)
    paired = []
    pair_cases = []
    task_resamples = np.random.default_rng(20261111).integers(0, 10, size=(10000, 10))
    for control in ['baseline', 'patch']:
        controls = {row['case_id']: row for row in rows if row['arm'] == control}
        for arm in ['relation', 'cross_view', 'temporal_stage']:
            for category in CATEGORIES + ['OOD']:
                selected = [row for row in rows if row['arm'] == arm and
                            (row['category'] == category or (category == 'OOD' and row['suite'] != 'clean'))]
                wins = sum(row['success'] > controls[row['case_id']]['success'] for row in selected)
                losses = sum(row['success'] < controls[row['case_id']]['success'] for row in selected)
                task_differences = np.array([np.mean([row['success'] - controls[row['case_id']]['success']
                    for row in selected if row['task_index'] == task]) for task in range(10)])
                bounds = np.quantile(task_differences[task_resamples].mean(axis=1) * 100, [.025, .975])
                paired.append(dict(arm=arm, control=control, category=category, wins=wins, losses=losses,
                                   same=len(selected) - wins - losses, net=wins - losses,
                                   difference_percentage_points=100 * (wins - losses) / len(selected),
                                   task_bootstrap_low_pp=float(bounds[0]), task_bootstrap_high_pp=float(bounds[1])))
            for row in [row for row in rows if row['arm'] == arm]:
                pair_cases.append(dict(arm=arm, control=control, case_id=row['case_id'], category=row['category'],
                    task_index=row['task_index'], method_success=row['success'],
                    control_success=controls[row['case_id']]['success'],
                    difference=row['success'] - controls[row['case_id']]['success']))
    csv_file(report_directory / 'paired_comparisons.csv', paired)
    csv_file(report_directory / 'paired_cases.csv', pair_cases)
    colors = ['#64748b', '#94a3b8', '#2563eb', '#0d9488', '#ea580c']
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.7), sharey=True)
    for axis, category, title in zip(axes, CATEGORIES, SHORT):
        values = [next(row for row in totals if row['arm'] == arm and row['category'] == category) for arm in ARMS]
        bars = axis.bar(range(5), [row['percent'] for row in values], color=colors)
        axis.bar_label(bars, labels=[f"{row['percent']:.1f}%" for row in values], fontsize=8, padding=3)
        axis.set_title(title)
        axis.set_xticks(range(5), LABELS, rotation=55, ha='right', fontsize=8)
        axis.set_ylim(0, 110)
        axis.set_yticks([0, 25, 50, 75, 100])
        axis.spines[['top', 'right']].set_visible(False)
    axes[0].set_ylabel('Success rate (%)')
    fig.suptitle('Clean LIBERO-10 training · fixed LIBERO-Plus visual subset · one seed', fontsize=11)
    fig.tight_layout()
    for suffix in ['png', 'pdf']:
        fig.savefig(report_directory / f'success_rates.{suffix}', dpi=200, bbox_inches='tight')
    plt.close(fig)
    curves = []
    training = {}
    fig, axes = plt.subplots(3, 3, figsize=(13, 10))
    for row_index, arm in enumerate(ARMS[2:]):
        directory = train_directory(arm)
        updates = [json.loads(line) for line in (directory / 'updates.jsonl').read_text().splitlines()]
        validation = sorted([json.loads(line) for line in (directory / 'validation_curve.jsonl').read_text().splitlines()], key=lambda row: row['step'])
        assert len(updates) == 2000 and [row['step'] for row in validation] == [0, 500, 1000, 1500, 2000]
        coverage = json.loads((directory / 'coverage.json').read_text())
        training[arm] = dict(unique_episodes=coverage['unique_episodes'], unique_windows=coverage['unique_windows'],
                            update_seconds=sum(row['seconds'] for row in updates),
                            peak_allocated_GiB=max(row['peak_allocated_bytes'] for row in updates) / 2**30,
                            auxiliary_weight=updates[0]['auxiliary_weight'],
                            validation_initial=validation[0], validation_final=validation[-1])
        for column, field in enumerate(['action_loss', 'alignment_loss', 'auxiliary_loss']):
            axis = axes[row_index, column]
            x = np.array([row['step'] for row in updates])
            y = np.array([row[field] for row in updates])
            axis.plot(x, y, alpha=.2, linewidth=.5, color=colors[row_index + 2], label='Train raw')
            axis.plot(x[99:], np.convolve(y, np.ones(100) / 100, mode='valid'),
                      color=colors[row_index + 2], linewidth=1.5, label='Train 100-update mean')
            axis.plot([row['step'] for row in validation], [row['mean_' + field] for row in validation],
                      'o-', color='#111827', markersize=4, label='Fixed validation')
            axis.set_title(f'{LABELS[row_index + 2]} · {field.replace("_", " ")}')
            axis.set_xlabel('Optimizer updates')
            axis.spines[['top', 'right']].set_visible(False)
            if row_index == 0 and column == 0:
                axis.legend(fontsize=7)
        for row in validation:
            curves.append(dict(arm=arm, step=row['step'], action_loss=row['mean_action_loss'],
                               patch_loss=row['mean_alignment_loss'], auxiliary_loss=row['mean_auxiliary_loss']))
    fig.tight_layout()
    for suffix in ['png', 'pdf']:
        fig.savefig(report_directory / f'learning_curves.{suffix}', dpi=180, bbox_inches='tight')
    plt.close(fig)
    csv_file(report_directory / 'validation_curves.csv', curves)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for arm, label, color in zip(ARMS, LABELS, colors):
        values = sorted([json.loads(line) for line in (train_directory(arm) / 'validation_curve.jsonl').read_text().splitlines()], key=lambda row: row['step'])
        axes[0].plot([row['step'] for row in values], [row['mean_action_loss'] for row in values], 'o-', label=label, color=color)
        if arm != 'baseline':
            axes[1].plot([row['step'] for row in values], [row['mean_alignment_loss'] for row in values], 'o-', label=label, color=color)
    for axis, title in zip(axes, ['Validation action loss', 'Validation Theia patch loss']):
        axis.set_title(title)
        axis.set_xlabel('Optimizer updates')
        axis.spines[['top', 'right']].set_visible(False)
        axis.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(report_directory / 'validation_comparison.png', dpi=200)
    plt.close(fig)
    write(report_directory / 'summary.json', dict(status='completed', trials=700, totals=totals, paired=paired,
          execution=execution, training=training, shared_storage=storage_check(),
          limitations=['one training seed', '20 clean and 120 Plus visual cases per arm',
                       'released C0 saw libero_all', 'fixed endpoint, no outcome-based selection',
                       'not full LIBERO-Plus', 'teacher temporal bank has extra offline exposure',
                       'exploratory task-bootstrap intervals omit training-seed variability and multiple-comparison adjustment']))
    print(json.dumps(dict(trials=len(rows), totals=totals,
                         paired_OOD=[row for row in paired if row['category'] == 'OOD']), indent=2))


if __name__ == '__main__':
    main()
