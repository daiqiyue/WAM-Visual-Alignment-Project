"""CPU-only actual-point curves; four fixed matched endpoints, no interpolation."""
import argparse
import datetime
import json
import os
from pathlib import Path
import numpy as np
from v21.common import HERE as BASE, ROOT, MODES, read, sha
from v21.evaluation.common import ORDER, LABELS, COMPARISONS, source_gate
from v13.orchestration.audit import write_csv


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '' and os.environ.get('SLURM_JOB_ID')
    parser = argparse.ArgumentParser()
    parser.add_argument('--step', type=int, choices=[500, 1000, 2000, 2500, 3500, 5000], required=True)
    args = parser.parse_args()
    training, evaluation = source_gate()
    destination = Path(__file__).resolve().parent / f'actual{args.step}_CPU_{os.environ["SLURM_JOB_ID"]}'
    destination.mkdir(exist_ok=False)
    metrics = ['mean_action_loss', 'mean_photometric_action_loss', 'mean_official_optical_action_loss',
               'mean_background_action_loss', 'mean_video_loss', 'mean_alignment_loss']
    titles = ['Clean action FM', 'Photometric action FM', 'Official optical action FM',
              'Background action FM', 'Video FM', 'OWN-clean optical memory relative MSE']
    paths = {}
    for setting, mode in zip(ORDER, [*MODES, *MODES]):
        parent = ROOT / 'alignment/v16' if setting.startswith('old_') else BASE
        label = 'native5000_attempt0' if setting.startswith('old_') else training['labels']['full']
        paths[setting] = parent / 'outputs' / label / mode / 'seed0'
    raw_train, raw_val, differences, checks = [], [], [], []
    actual_steps = [s for s in training['validation_steps']['full'] if s <= args.step]
    endpoints = {}
    for setting in ORDER:
        out = paths[setting]
        rows = [json.loads(line) for line in (out / 'updates.jsonl').read_text().splitlines()[:args.step]]
        assert len(rows) == args.step
        assert [r['step'] for r in rows] == list(range(1, args.step + 1))
        assert [r['sample'] for r in rows] == training['training_sequence'][:args.step]
        for row in rows:
            raw_train.append(dict(setting=setting, step=row['step'], sample=row['sample'],
                action_loss=row['action_loss'], video_loss=row['video_loss'],
                alignment_loss=row['alignment_loss'], alignment_weight=row['alignment_weight'], grad_norm=row['grad_norm']))
        for step in actual_steps:
            path = out / f'validation_{step:05d}.json'
            value = read(path)
            assert value['windows'] == 20 and len(value['samples']) == 20
            assert [r['sample'] for r in value['samples']] == [r['sample'] for r in read(paths[ORDER[0]] / f'validation_{step:05d}.json')['samples']]
            raw_val.append(dict(setting=setting, step=step, windows=value['windows'],
                                **{key: value[key] for key in metrics}))
            checks.append(dict(setting=setting, step=step, source=str(path), sha256=sha(path),
                               video_valid_windows=value['video_loss_windows']))
            if step == args.step:
                endpoints[setting] = value
    for control, method in COMPARISONS:
        for metric in metrics:
            a, b = endpoints[control][metric], endpoints[method][metric]
            field = metric[5:]
            task_means = []
            for task in range(10):
                va = [r[field] for r in endpoints[control]['samples'] if r['task_index'] == task and r[field] is not None]
                vb = [r[field] for r in endpoints[method]['samples'] if r['task_index'] == task and r[field] is not None]
                assert len(va) == len(vb) and va
                task_means.append(float(np.mean(vb) - np.mean(va)))
            differences.append(dict(control=control, method=method, metric=metric,
                control_value=a, method_value=b, relative_percent=100 * (b / a - 1) if a else None,
                lower_dataset_tasks=sum(v < 0 for v in task_means), higher_dataset_tasks=sum(v > 0 for v in task_means)))
    for name, rows in [('training_raw.csv', raw_train), ('validation_raw.csv', raw_val),
                       ('paired_endpoint_differences.csv', differences), ('source_measurements.csv', checks)]:
        write_csv(destination / name, rows)
    storage = read(ROOT / 'alignment/v6/storage.json')
    figures = Path(storage['assets_root']) / f'figures/v21_optical_background/curves{args.step}_CPU_{os.environ["SLURM_JOB_ID"]}'
    figures.mkdir(parents=True, exist_ok=False)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors = ['#94a7b5', '#447e9d', '#d9ad6c', '#a35c36']
    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    for axis, metric, title in zip(axes.flat, metrics, titles):
        for setting, label, color in zip(ORDER, LABELS, colors):
            part = [r for r in raw_val if r['setting'] == setting]
            axis.plot([r['step'] for r in part], [r[metric] for r in part],
                      marker='o', ms=4, lw=1.3, label=label, color=color)
        axis.set_title(title)
        axis.set_xlabel('Actual optimizer updates')
        axis.grid(alpha=.15)
        axis.spines[['top', 'right']].set_visible(False)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc='upper center', ncol=2, frameon=False)
    fig.suptitle('Original20 fixed validation windows; raw measured points', y=.89, fontsize=12)
    fig.text(.5, .005, 'Lines only connect measured points. No142-window means spliced in; losses do not establish control gains.',
             ha='center', fontsize=9)
    fig.tight_layout(rect=[0, .035, 1, .86])
    for ext in ['png', 'pdf']:
        fig.savefig(figures / f'validation_raw_points.{ext}', dpi=180, bbox_inches='tight')
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for axis, field, title in zip(axes, ['action_loss', 'video_loss', 'alignment_loss'],
                                  ['Training action FM', 'Training video FM (valid futures)', 'Augmented OWN-clean memory error']):
        for setting, label, color in zip(ORDER, LABELS, colors):
            part = [r for r in raw_train if r['setting'] == setting]
            x = np.array([r['step'] for r in part])
            y = np.array([r[field] if r[field] is not None else np.nan for r in part])
            axis.scatter(x, y, s=2, alpha=.12, color=color)
            window = 100
            smooth = np.array([np.nanmean(y[i - window + 1:i + 1]) for i in range(window - 1, len(y))])
            axis.plot(x[window - 1:], smooth, lw=1.4, color=color, label=label)
        axis.set_title(title)
        axis.set_xlabel('Actual optimizer updates')
        axis.set_ylim(bottom=0)
        axis.grid(alpha=.15)
    fig.legend(*axes[0].get_legend_handles_labels(), loc='upper center', ncol=2, frameon=False)
    fig.text(.5, .005, 'Raw points + trailing100-update mean. Augmented train domains differ; weight0 error is diagnostic only.',
             ha='center', fontsize=9)
    fig.tight_layout(rect=[0, .04, 1, .83])
    for ext in ['png', 'pdf']:
        fig.savefig(figures / f'training_raw_and_smooth.{ext}', dpi=180, bbox_inches='tight')
    plt.close(fig)
    result = dict(state='completed_CPU_actual_point_curves_no_new_model_computation',
        CPU_job=os.environ['SLURM_JOB_ID'], checked_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        step=args.step, validation_steps=actual_steps, training_plan_sha256=training['identity_sha256'],
        evaluation_source_sha256=evaluation['identity_sha256'], raw_training_rows=len(raw_train),
        raw_validation_rows=len(raw_val), same_original20_samples=True,
        differences=differences, figures=str(figures), AI_image_review='pending actual inspection',
        new_training_updates=0, new_GPU_seconds=0, new_policy_rollouts=0, success_rate=None, goal_achieved=False,
        limits='Two new runs may still be training; no full-training completion, plateau or control claim from partial curves. '
               'Memory target moves with student; training augmented images differ by domain; original20 held-out episodes only.')
    with (destination / 'summary.json').open('x') as stream:
        stream.write(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'differences'}, indent=2), flush=True)


if __name__ == '__main__':
    main()
