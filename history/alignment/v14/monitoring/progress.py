"""Read-only CPU progress and plots for the frozen three-arm v14 experiment."""
import argparse
import csv
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess


ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / 'alignment/v14'
MODES = ['native_photometric', 'native_background_aug', 'native_background_readout']
NAMES = ['Photometric baseline', 'Background augmentation', 'Background + readout alignment']
COLORS = ['#737b86', '#287bb5', '#d27830']
FIELDS = ['sample', 'action_loss', 'clean_action_loss', 'augmented_action_loss',
          'alignment_loss', 'video_loss', 'grad_norm', 'augmentation', 'alignment_weight']
VALIDATION = [
    ('mean_action_loss', 'Clean action FM'),
    ('mean_photometric_action_loss', 'Photometric action FM'),
    ('mean_background_action_loss', 'Background action FM'),
    ('mean_video_loss', 'Clean video FM'),
    ('mean_photometric_readout_error', 'Photometric readout relative MSE'),
    ('mean_background_readout_error', 'Background readout relative MSE'),
]


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def read_lines(path):
    raw = path.read_bytes() if path.exists() else b''
    lines = raw.splitlines(keepends=True)
    partial = bool(lines and not lines[-1].endswith(b'\n'))
    if partial:
        lines = lines[:-1]
    return [json.loads(line) for line in lines if line.strip()], sha(raw), partial


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def write_csv(path, rows):
    if not rows:
        path.write_text('mode,step\n')
        return
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def accounting(ids):
    result = subprocess.check_output(
        ['sacct', '-j', ','.join(ids), '-n', '-P', '--format=JobID,State,ElapsedRaw,ExitCode'],
        text=True)
    rows = {}
    for line in result.splitlines():
        job, state, elapsed, exitcode = line.split('|')[:4]
        if job in ids:
            rows[job] = dict(state=state, allocated_seconds=int(elapsed), exit_code=exitcode,
                             GPUs=1, allocated_GPU_seconds=int(elapsed))
    return rows


def paired_validation(plan):
    """Compare every common, predeclared checkpoint on exactly the same windows."""
    metrics = [('action_loss', 'clean_action_FM'),
               ('photometric_action_loss', 'photometric_action_FM'),
               ('background_action_loss', 'background_action_FM'),
               ('video_loss', 'clean_video_FM'),
               ('photometric_readout_error', 'photometric_readout_relative_MSE'),
               ('background_readout_error', 'background_readout_relative_MSE')]
    comparisons = [(MODES[0], MODES[1]), (MODES[1], MODES[2]), (MODES[0], MODES[2])]
    summaries, samples, sources = [], [], {}
    for step in [0, 500, 1000, 2000]:
        values = {}
        for mode in MODES:
            path = BASE/'outputs'/plan['labels']['full']/mode/f'seed0/validation_{step:05d}.json'
            if path.exists():
                raw = path.read_bytes()
                values[mode] = json.loads(raw)
                sources[str(path)] = sha(raw)
        for control, method in comparisons:
            if control not in values or method not in values:
                continue
            before = values[control]['samples']; after = values[method]['samples']
            assert len(before) == len(after) == 20
            assert [(r['sample'], r['task_index']) for r in before] == [(r['sample'], r['task_index']) for r in after]
            for key, metric in metrics:
                pairs = [(a, b) for a, b in zip(before, after)
                         if a.get(key) is not None and b.get(key) is not None]
                if not pairs:
                    continue
                tasks = sorted({a['task_index'] for a, _ in pairs})
                task_differences = {t: statistics.mean(b[key] - a[key] for a, b in pairs if a['task_index'] == t)
                                    for t in tasks}
                control_mean = statistics.mean(a[key] for a, _ in pairs)
                method_mean = statistics.mean(b[key] for _, b in pairs)
                summaries.append(dict(step=step, control=control, method=method, metric=metric,
                                      windows=len(pairs), episodes=10, tasks=len(tasks),
                                      control_mean=control_mean, method_mean=method_mean,
                                      difference=method_mean-control_mean,
                                      method_relative_percent=(100*(method_mean/control_mean-1)) if control_mean else None,
                                      tasks_with_lower_error=sum(d < 0 for d in task_differences.values()),
                                      tasks_with_higher_error=sum(d > 0 for d in task_differences.values()),
                                      target_scope='moving clean student of each model' if 'readout' in key else 'identical held-out targets and random-number rule'))
                samples.extend(dict(step=step, control=control, method=method, metric=metric,
                                    sample=a['sample'], task_index=a['task_index'],
                                    control_value=a[key], method_value=b[key], difference=b[key]-a[key])
                               for a, b in pairs)
    return summaries, samples, sources


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--label', required=True)
    args = parser.parse_args()
    assert args.label.replace('_', '').replace('-', '').isalnum()
    assert os.environ.get('SLURM_JOB_ID') and os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    here = BASE / 'monitoring' / args.label
    here.mkdir(exist_ok=False)
    plan = read_json(BASE / 'training_plan.json')
    evaluation = read_json(BASE / 'evaluation/protocol.json')
    source_checks = {}
    for source_plan, name in [(plan, 'training'), (evaluation, 'evaluation')]:
        mismatches = [name for name, expected in source_plan['sources'].items()
                      if sha((ROOT / name).read_bytes()) != expected]
        source_checks[name] = dict(files=len(source_plan['sources']), mismatches=mismatches)
        assert not mismatches, mismatches
    admissions = read_json(BASE / 'smoke_admission.json')
    assert admissions['passed'] and admissions['plan_sha256'] == plan['identity_sha256']
    full_jobs = read_json(BASE / 'training_jobs/full_jobs.json')
    models, training_rows, validation_rows = [], [], []
    init_values = []
    for mode in MODES:
        output = BASE / 'outputs' / plan['labels']['full'] / mode / 'seed0'
        status = read_json(output / 'status.json')
        rows, updates_sha, partial = read_lines(output / 'updates.jsonl')
        vals, val_sha, val_partial = read_lines(output / 'validation_curve.jsonl')
        smoke, _, _ = read_lines(BASE / 'outputs' / plan['labels']['smoke'] / mode / 'seed0/updates.jsonl')
        assert len(rows) <= 2000 and all(row['step'] == i + 1 for i, row in enumerate(rows))
        assert all(all(math.isfinite(row[key]) for key in ['action_loss', 'alignment_loss', 'grad_norm'])
                   for row in rows)
        prefix_count = min(16, len(rows))
        assert all(row[key] == smoke[i][key] for i, row in enumerate(rows[:prefix_count])
                   for key in FIELDS), mode
        initial = read_json(output / 'validation_00000.json')
        init_values.append({key: initial[key] for key, _ in VALIDATION})
        initial_parity = read_json(output / 'initial_parity.json')
        contract = read_json(output / 'input_contract.json')
        assert contract['current_only_RGB_but_future_noise_slots']
        assert contract['action_path_accepts_only_current_observation']
        assert not contract['mapping']['GT_future_in_condition']
        effective_weight = plan['alignment_weights'][mode]
        assert all(row['alignment_weight'] == effective_weight for row in rows)
        initial_weights = read_json(output / 'initialization.json')['initial_action_and_bridge_sha256']
        gate = BASE / f'full_{mode}_admission.json'
        gate_value = read_json(gate) if gate.exists() else None
        model = dict(mode=mode, GPU_job=full_jobs['jobs'][mode]['GPU'],
                     reported_status=status['status'], actual_logged_optimizer_updates=len(rows),
                     status_updates=status['updates_completed'], planned_updates=2000,
                     optimizer_probes_count_as_training_updates=False,
                     actual_unique_windows=len({r['sample'] for r in rows}),
                     actual_unique_episodes=len({r['episode_index'] for r in rows}),
                     first16_smoke_replay='passed' if prefix_count == 16 else 'pending',
                     compared_prefix=prefix_count, independent_C0_initialization=initial_weights,
                     initial_parity=initial_parity, no_future_input_contract=contract,
                     effective_readout_weight=effective_weight,
                     measured_validation_steps=[r['step'] for r in vals],
                     median_seconds_per_update=statistics.median([r['seconds'] for r in rows]) if rows else None,
                     maximum_peak_allocated_bytes=max((r['peak_allocated_bytes'] for r in rows), default=None),
                     complete_CPU_admission=gate_value,
                     source_files=dict(updates=dict(path=str(output/'updates.jsonl'), sha256=updates_sha,
                                                   ignored_unterminated_final_line=partial),
                                       validation=dict(path=str(output/'validation_curve.jsonl'), sha256=val_sha,
                                                       ignored_unterminated_final_line=val_partial)))
        models.append(model)
        for row in rows:
            training_rows.append(dict(mode=mode, **{key: value for key, value in row.items()
                                                  if key not in ['augmentation', 'diagnostics']}))
        validation_rows.extend(dict(mode=mode, **row) for row in vals)
    assert all(value == init_values[0] for value in init_values)
    assert len({r['independent_C0_initialization'] for r in models}) == 1
    cache_ids = ['6888174', '6888431', '6888432', '6888433']
    smoke_ids = ['6888461']
    training_ids = [full_jobs['jobs'][mode]['GPU'] for mode in MODES]
    jobs = accounting(cache_ids + smoke_ids + training_ids)
    cache = read_json(BASE / 'paired_data/render_audit.json')
    report = dict(status='read_only_measured_training_snapshot',
                  captured_UTC=dt.datetime.now(dt.timezone.utc).isoformat(), CPU_job=os.environ['SLURM_JOB_ID'],
                  monitoring_source_sha256=sha(Path(__file__).read_bytes()),
                  training_plan_sha256=plan['identity_sha256'], evaluation_protocol_sha256=evaluation['identity_sha256'],
                  source_checks=source_checks, models=models, initial_C0_common_validation=init_values[0],
                  data=dict(cache_episodes=cache['cached_episodes'], train_episodes=cache['train_episodes'],
                            validation_episodes=cache['validation_episodes'], unique_cached_windows=cache['unique_windows'],
                            cache_bytes=cache['RGB_cache_bytes'], original_episode_split=[308, 71],
                            training_sequence_length=2000, planned_unique_training_windows=1987),
                  GPU_jobs=jobs, user_GPU_hour_cap=None,
                  inference_teacher=False, new_control_success_rate=None,
                  limitations=['Readout targets move with each model; errors are not external-teacher rankings.',
                               'Augmented training loss uses different inputs in the photometric and background arms.',
                               'Validation uses common inputs; only actual measured points are plotted.',
                               'Loss changes do not establish closed-loop robustness.',
                               'Costs here exclude earlier backend diagnostic attempts; old costs remain preserved.'])
    write_csv(here/'training.csv', training_rows)
    # DictWriter handles nested unused fields as strings; scalar metrics retain original precision.
    write_csv(here/'validation.csv', validation_rows)
    comparisons, paired_samples, comparison_sources = paired_validation(plan)
    write_csv(here/'paired_validation_summary.csv', comparisons)
    write_csv(here/'paired_validation_windows.csv', paired_samples)
    report['paired_offline_validation'] = dict(
        comparisons=comparisons, source_sha256=comparison_sources,
        fixed_steps=[0, 500, 1000, 2000], missing_steps='unavailable; never imputed or score-selected',
        interpretation='Negative relative-percent error means lower offline loss, not control improvement. Readout targets move with each model.')
    figures = Path(read_json(ROOT/'alignment/v6/storage.json')['assets_root']) / 'figures/v14_native_background_training' / args.label
    figures.mkdir(parents=True, exist_ok=False)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.9))
    for ax, (key, title) in zip(axes.flat, VALIDATION):
        for mode, name, color in zip(MODES, NAMES, COLORS):
            values = [r for r in validation_rows if r['mode'] == mode and r.get(key) is not None]
            if values:
                ax.plot([r['step'] for r in values], [r[key] for r in values], 'o-', color=color, label=name)
        ax.set_title(title); ax.set_xlabel('Optimizer updates'); ax.grid(alpha=.18)
    axes.flat[0].legend(fontsize=8)
    fig.suptitle('v14: common held-out validation inputs (measured points only)')
    fig.text(.5, .013, '20 windows / 10 held-out episodes; readout targets move with each model. No rollout benefit inferred.', ha='center', fontsize=9)
    fig.tight_layout(rect=(0, .035, 1, .96))
    validation_figure = figures/'validation_losses.png'
    fig.savefig(validation_figure, dpi=180); fig.savefig(figures/'validation_losses.pdf'); plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.7))
    for ax, key, title in zip(axes, ['clean_action_loss', 'augmented_action_loss', 'alignment_loss'],
                             ['Clean action FM', 'Arm-specific augmented action FM', 'Unweighted readout relative MSE']):
        for mode, name, color in zip(MODES, NAMES, COLORS):
            values = [r for r in training_rows if r['mode'] == mode and r.get(key) is not None]
            if not values:
                continue
            x = np.array([r['step'] for r in values]); y = np.array([r[key] for r in values])
            ax.plot(x, y, color=color, alpha=.16, linewidth=.6)
            width = min(50, len(y))
            ax.plot(x[width-1:], np.convolve(y, np.ones(width)/width, mode='valid'), color=color,
                    linewidth=1.6, label=name)
        ax.set_title(title); ax.set_xlabel('Optimizer updates'); ax.grid(alpha=.18)
    axes[0].legend(fontsize=8)
    fig.suptitle('v14 training: raw samples + trailing 50-update mean (or available prefix)')
    fig.text(.5, .015, 'Training augmentation differs by arm. Auxiliary weight: 0 / 0 / 0.1. Raw values retained in CSV.', ha='center', fontsize=9)
    fig.tight_layout(rect=(0, .05, 1, .94))
    training_figure = figures/'training_losses.png'
    fig.savefig(training_figure, dpi=180); fig.savefig(figures/'training_losses.pdf'); plt.close(fig)
    report['figures'] = {'validation':str(validation_figure), 'training':str(training_figure)}
    write_json(here/'snapshot.json', report)
    (here/'monitoring_source.py').write_bytes(Path(__file__).read_bytes())
    (BASE/'monitoring/latest.json').write_text(json.dumps(dict(snapshot=str(here/'snapshot.json'), figures=report['figures']), indent=2)+'\n')
    lines = ['# v14 measured training progress', '', f"Captured UTC: {report['captured_UTC']}", '',
             '| Arm | Logged updates | Unique episodes | Unique windows | Validation steps | CPU full admission |',
             '|---|---:|---:|---:|---|---|']
    for model in models:
        gate = model['complete_CPU_admission']
        lines.append(f"| {model['mode']} | {model['actual_logged_optimizer_updates']}/2000 | {model['actual_unique_episodes']} | "
                     f"{model['actual_unique_windows']} | {model['measured_validation_steps']} | {gate['passed'] if gate else 'pending'} |")
    lines += ['', 'All three initial C0 weights and common validation metrics match exactly. The first16 updates replay each actual smoke exactly.',
              'No new closed-loop success rate is available in this training report. Evaluation remains fixed to2000 and the predeclared40 old development cases per arm.',
              '', f"Validation plot: {validation_figure}", f"Training plot: {training_figure}", '',
              'Readout error is measured for every arm, but only the third arm applies its gradient. The targets are each model’s moving detached clean readouts.']
    if comparisons:
        lines += ['', '## Every available matched validation point', '',
                  'Lower error is negative in the relative difference column. These are offline diagnostics, not rollout success rates.', '',
                  '| Step | Control | Method | Metric | Control | Method | Relative difference | Tasks with lower error |',
                  '|---:|---|---|---|---:|---:|---:|---:|']
        for row in comparisons:
            difference = row['method_relative_percent']
            text = f'{difference:+.2f}%' if difference is not None else 'unavailable'
            lines.append(f"| {row['step']} | {row['control']} | {row['method']} | {row['metric']} | "
                         f"{row['control_mean']:.7g} | {row['method_mean']:.7g} | {text} | "
                         f"{row['tasks_with_lower_error']}/{row['tasks']} |")
    (here/'progress.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(dict(snapshot=str(here/'snapshot.json'), progress=str(here/'progress.md'),
                          updates={r['mode']:r['actual_logged_optimizer_updates'] for r in models},
                          figures=report['figures']), indent=2), flush=True)


if __name__ == '__main__':
    main()
