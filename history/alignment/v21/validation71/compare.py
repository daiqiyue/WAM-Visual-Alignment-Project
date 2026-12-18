"""Four fixed5000 endpoints, exact142 windows, all predeclared metrics and contrasts."""
import collections
import datetime
import json
import os
from pathlib import Path
import numpy as np
from v13.orchestration.audit import write_csv
from v21.evaluation.common import ORDER, LABELS, COMPARISONS
from .common import (HERE, ROOT, SETTINGS, plan_gate, reused_memory,
                     read, sha, completed, output)


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '' and os.environ.get('SLURM_JOB_ID')
    plan = plan_gate()
    _, _, reused = reused_memory()
    values = {'old_memory': reused}
    accounts, originals = [], {}
    for setting in SETTINGS:
        proof = read(HERE / f'{setting}_admission.json')
        assert proof['passed'] and proof['plan_sha256'] == plan['identity_sha256']
        completed(proof['CPU_job'])
        seconds = completed(proof['GPU_job'])
        assert seconds == proof['allocated_GPU_seconds']
        accounts.append(dict(setting=setting, GPU_job=proof['GPU_job'], allocated_GPU_seconds=seconds))
        resultpath = output(setting) / 'GPU_result.json'
        assert sha(resultpath) == proof['GPU_result_sha256']
        result = read(resultpath)
        assert sha(result['metrics_path']) == result['metrics_sha256']
        assert result['original20_scalar_parity']['passed']
        values[setting] = read(result['metrics_path'])
        originals[setting] = result['original20_scalar_parity']['scalar_checks']
    reference = values[ORDER[0]]
    for value in values.values():
        assert value['windows'] == 142 and value['episodes'] == 71
        assert [r['sample'] for r in value['samples']] == [r['sample'] for r in reference['samples']]
        assert [r['task_index'] for r in value['samples']] == [r['task_index'] for r in reference['samples']]
    counts = collections.Counter(r['sample'].split(':')[0] for r in reference['samples'])
    assert len(counts) == 71 and set(counts.values()) == {2}
    destination = HERE / 'comparison_actual142'
    destination.mkdir(exist_ok=False)
    endpoints, contrasts, windows, episodes, tasks = [], [], [], [], []
    for metric in plan['reported_metrics']:
        field = metric[5:]
        for setting in ORDER:
            data = values[setting]
            valid = [r for r in data['samples'] if r[field] is not None]
            means = [float(np.mean([r[field] for r in valid if r['task_index'] == task])) for task in range(10)]
            assert data[metric] == float(np.mean([r[field] for r in valid]))
            endpoints.append(dict(setting=setting, metric=metric, valid_windows=len(valid),
                window_micro_mean=data[metric], equal10_dataset_task_macro_mean=float(np.mean(means))))
        for control, method in COMPARISONS:
            valid = []
            for a, b in zip(values[control]['samples'], values[method]['samples']):
                assert (a[field] is None) == (b[field] is None)
                if a[field] is None:
                    continue
                row = dict(control=control, method=method, metric=metric, sample=a['sample'],
                    dataset_task_index=a['task_index'], episode=a['sample'].split(':')[0],
                    control_value=a[field], method_value=b[field], difference=b[field] - a[field])
                windows.append(row)
                valid.append(row)
            pair_tasks, pair_episodes = [], []
            for task in range(10):
                group = [r for r in valid if r['dataset_task_index'] == task]
                assert group
                left, right = [float(np.mean([r[k] for r in group])) for k in ['control_value', 'method_value']]
                pair_tasks.append(dict(control=control, method=method, metric=metric,
                    dataset_task_index=task, windows=len(group), control_value=left,
                    method_value=right, difference=right - left))
            tasks.extend(pair_tasks)
            for episode in sorted(counts):
                group = [r for r in valid if r['episode'] == episode]
                if not group:
                    continue
                left, right = [float(np.mean([r[k] for r in group])) for k in ['control_value', 'method_value']]
                pair_episodes.append(dict(control=control, method=method, metric=metric,
                    episode=episode, dataset_task_index=group[0]['dataset_task_index'], windows=len(group),
                    control_value=left, method_value=right, difference=right - left))
            episodes.extend(pair_episodes)
            for scope in ['window_micro', 'equal10_dataset_task_macro']:
                group = valid if scope == 'window_micro' else pair_tasks
                left, right = [float(np.mean([r[k] for r in group])) for k in ['control_value', 'method_value']]
                contrasts.append(dict(control=control, method=method, metric=metric, aggregation=scope,
                    control_value=left, method_value=right, difference=right - left,
                    relative_percent=100 * (right / left - 1) if left else None,
                    valid_windows=len(valid), episodes=len(pair_episodes),
                    lower_windows=sum(r['difference'] < 0 for r in valid),
                    lower_episodes=sum(r['difference'] < 0 for r in pair_episodes),
                    lower_dataset_tasks=sum(r['difference'] < 0 for r in pair_tasks)))
    for filename, rows in [('endpoints.csv', endpoints), ('contrasts.csv', contrasts),
                           ('paired_windows.csv', windows), ('paired_episodes.csv', episodes), ('dataset_tasks.csv', tasks)]:
        write_csv(destination / filename, rows)
    storage = read(ROOT / 'alignment/v6/storage.json')
    figures = Path(storage['assets_root']) / f'figures/v21_optical_background/validation71_CPU_{os.environ["SLURM_JOB_ID"]}'
    figures.mkdir(parents=True, exist_ok=False)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors = ['#94a7b5', '#447e9d', '#d9ad6c', '#a35c36']
    short = ['Old aug', 'Old + Mem', 'New aug', 'New + Mem']
    titles = ['Clean action FM', 'Photometric action FM', 'Official optical action FM',
              'Background action FM', 'Video FM', 'OWN-clean memory relative MSE']
    for names, labels, shape, filename in [
        (plan['reported_metrics'][:6], titles, (2, 3), 'common_losses'),
        (plan['reported_metrics'][6:], ['Clean', 'Photometric', 'Official optical', 'Background'], (1, 4), 'fixed_C0_memory')]:
        fig, axes = plt.subplots(*shape, figsize=(12, 7 if shape[0] == 2 else 4))
        for axis, metric, title in zip(axes.flat, names, labels):
            axis.bar(short, [values[s][metric] for s in ORDER], color=colors)
            axis.set_title(title)
            axis.tick_params(axis='x', labelsize=7, rotation=15)
            axis.grid(axis='y', alpha=.15)
            axis.set_ylim(bottom=0)
        fig.suptitle('Fixed5,000 seed0 endpoints: 142 windows / 71 held-out episodes\n'
                     + ('Common fixed-C0 readout diagnostic, not the actual training target' if filename == 'fixed_C0_memory'
                        else 'Offline losses; separate from original20 curves and control success'))
        fig.tight_layout()
        for ext in ['png', 'pdf']:
            fig.savefig(figures / f'{filename}.{ext}', dpi=180, bbox_inches='tight')
        plt.close(fig)
    result = dict(state='completed_four_admitted_fixed5000_endpoints142_windows',
        CPU_job=os.environ['SLURM_JOB_ID'], checked_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        plan_sha256=plan['identity_sha256'], windows=142, episodes=71, settings=ORDER,
        reused_old_Memory=True, original20_scalar_checks=originals,
        endpoint_summaries=endpoints, paired_contrasts=contrasts,
        new_GPU_validation_accounting=accounts, new_GPU_validation_seconds=sum(r['allocated_GPU_seconds'] for r in accounts),
        cost_scope='Three new142 model validations only; old Memory and all native/optical data reused, not recharged',
        figures=str(figures), AI_image_review='pending actual inspection', human_reviews=0,
        new_training_updates=0, new_policy_rollouts=0, success_rate=None, goal_achieved=False,
        limits='No checkpoint selected. Current/future Gaussian policy protocol unchanged. No real future enters actor. '
            'C0 saw libero_all before LIBERO10 post-training. Dataset task IDs differ from policy IDs. '
            'Lower loss or closer common-C0 memory alone is not an OOD control benefit; different-teacher MSE not ranked.')
    with (destination / 'summary.json').open('x') as stream:
        stream.write(json.dumps(result, indent=2) + '\n')
    lines = ['# v21：71验证episode的固定5,000端点', '', result['limits'], '',
        '142窗口来自全部71个原保留episode，每个两个固定时刻；不加入训练。旧Memory端点直接复用，'
        '新计算原Aug与两组v21；全部原20输入/每项标量必须精确复现后接纳。原20学习曲线与本表分开。', '',
        '| Metric (micro mean) | Old aug | Old + Memory | New aug | New + Memory |', '|---|---:|---:|---:|---:|']
    for metric in plan['reported_metrics']:
        lines.append('| ' + metric + ' | ' + ' | '.join(f'{values[s][metric]:.8f}' for s in ORDER) + ' |')
    lines += ['', f"三次新只读验证分配GPU {result['new_GPU_validation_seconds']}秒；旧数据/旧Memory不重计。",
              '', '所有窗口、episode、dataset-task配对差异保留CSV；图表只展示已测值。'
              '动作success仍以独立闭环报告为准；common-C0是额外诊断，不改写原Memory目标或把无对齐误叫teacher训练。']
    with (destination / 'report.md').open('x') as stream:
        stream.write('\n'.join(lines) + '\n')
    print(json.dumps({k: v for k, v in result.items() if k not in ['endpoint_summaries', 'paired_contrasts']}, indent=2))


if __name__ == '__main__':
    main()
