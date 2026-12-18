"""CPU-only matched progress from existing validation files; never selects a checkpoint."""
import argparse
import datetime
import json
import os
from pathlib import Path
import numpy as np
from v19.training_common import ROOT, HERE as BASE, MODES, load_plan, read, sha
from .curves import csv_file

HERE = Path(__file__).resolve().parent


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '' and os.environ.get('SLURM_JOB_ID')
    parser = argparse.ArgumentParser()
    parser.add_argument('--step', type=int, choices=[500, 1000, 2000, 2500, 3500, 5000], required=True)
    args = parser.parse_args()
    plan = load_plan()
    target = HERE / f'milestone{args.step}_CPU_{os.environ["SLURM_JOB_ID"]}'
    target.mkdir(exist_ok=False)
    settings = [('Memory', ROOT / 'alignment/v16/outputs/native5000_attempt0/native_official_memory/seed0'),
                ('Theia 1.74', ROOT / 'alignment/v18/outputs/theia5000_attempt0/native_memory_theia_current/seed0'),
                ('Theia 0.174', BASE / 'outputs/theia5000_attempt0/native_memory_theia_current/seed0')]
    fields = ['mean_action_loss', 'mean_official_optical_action_loss', 'mean_background_action_loss',
              'mean_video_loss', 'mean_alignment_loss', 'mean_semantic_loss']
    raw_fields = ['clean_action_loss', 'augmented_action_loss', 'video_loss', 'alignment_loss', 'semantic_loss', 'semantic_weight', 'grad_norm']
    steps = [step for step in plan['validation_steps']['full'] if step <= args.step]
    metrics, raw, coverage, sources = [], [], [], {}
    reference = None
    for label, directory in settings:
        path = directory / 'updates.jsonl'
        # The active writer can end in an incomplete last line. Read only the
        # requested, complete prefix; never restart a GPU job for an observer race.
        lines = path.read_text().splitlines()
        assert len(lines) >= args.step
        updates = [json.loads(line) for line in lines[:args.step]]
        assert [r['step'] for r in updates] == list(range(1, args.step + 1))
        assert [r['sample'] for r in updates] == plan['training_sequence'][:args.step]
        for row in updates:
            raw.append(dict(setting=label, step=row['step'], sample=row['sample'], **{key: row.get(key) for key in raw_fields}))
        coverage.append(dict(setting=label, updates=args.step, episodes=len({r['episode_index'] for r in updates}),
                             windows=len({r['sample'] for r in updates}), clipped_norm_gt1=sum(r['grad_norm'] > 1 for r in updates),
                             median_global_norm=float(np.median([r['grad_norm'] for r in updates]))))
        for step in steps:
            path = directory / f'validation_{step:05d}.json'
            value = read(path)
            keys = [r['sample'] for r in value['samples']]
            if reference is None:
                reference = keys
            assert keys == reference and value['windows'] == 20 and value['episodes'] == 10
            sources[str(path)] = sha(path)
            metrics.append(dict(setting=label, step=step, **{key: value.get(key) for key in fields}))
    csv_file(target / 'raw_training_prefix.csv', raw)
    csv_file(target / 'validation_actual_points.csv', metrics)
    comparisons = []
    method = next(r for r in metrics if r['setting'] == 'Theia 0.174' and r['step'] == args.step)
    for control in ['Memory', 'Theia 1.74']:
        old = next(r for r in metrics if r['setting'] == control and r['step'] == args.step)
        for field in fields:
            comparisons.append(dict(control=control, method='Theia 0.174', metric=field, method_value=method[field],
                                    control_value=old[field], change_percent=None if old[field] in [None, 0] else 100 * (method[field] / old[field] - 1)))
    csv_file(target / 'matched_milestone_comparison.csv', comparisons)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    storage = read(ROOT / 'alignment/v6/storage.json')
    figures = Path(storage['assets_root']) / f'figures/v19_weight_tenth/step{args.step}_CPU_{os.environ["SLURM_JOB_ID"]}'
    figures.mkdir(parents=True, exist_ok=False)
    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    titles = ['Clean action FM', 'Official optical action FM', 'Background action FM', 'Video FM', 'Memory relative MSE', 'Theia loss (unweighted)']
    for axis, field, title in zip(axes.flat, fields, titles):
        for (label, _), color in zip(settings, ['#df9c39', '#ae6aa5', '#4b8d9a']):
            points = [r for r in metrics if r['setting'] == label and r[field] is not None]
            if points:
                axis.plot([r['step'] for r in points], [r[field] for r in points], 'o-', color=color, label=label, markersize=4)
        axis.set_title(title)
        axis.set_xlabel('Optimizer updates')
        axis.grid(alpha=.15)
    axes.flat[0].legend(frameon=False)
    fig.suptitle(f'Actual validation through {args.step} updates; fixed20 windows /10 episodes')
    fig.tight_layout()
    for extension in ['png', 'pdf']:
        fig.savefig(figures / f'validation_losses.{extension}', dpi=180, bbox_inches='tight')
    plt.close(fig)
    result = dict(status='completed_CPU_existing_milestone_progress', CPU_job=os.environ['SLURM_JOB_ID'],
                  checked_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(), training_plan_sha256=plan['identity_sha256'],
                  analysis_code_sha256=sha(Path(__file__)), milestone=args.step, actual_validation_steps=steps,
                  raw_rows=len(raw), new_training_rows=args.step, reused_training_rows=2 * args.step,
                  validation_windows=20, independent_validation_episodes=10, coverage=coverage,
                  final_measured_values=[r for r in metrics if r['step'] == args.step], matched_comparisons=comparisons,
                  validation_files_sha256=sources, figures=str(figures), AI_image_review='pending actual inspection', human_reviews=0,
                  new_GPU_jobs=0, new_validation_computation=0, new_rollouts=0, final5000_selection_unchanged=True,
                  limits='Early measured validation only, not convergence or control gains. Missing Theia baseline metrics are unavailable, not zero. Lines connect actual points; all raw values retained. Original final5000 and40 development cases remain fixed.')
    (target / 'summary.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: v for k, v in result.items() if k not in ['validation_files_sha256', 'matched_comparisons']}, indent=2), flush=True)


if __name__ == '__main__':
    main()
