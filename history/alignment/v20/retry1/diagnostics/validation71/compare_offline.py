"""Compare both predeclared5000 endpoints only after actual142 CPU admissions."""
import collections
import csv
import datetime
import hashlib
import json
import os
from pathlib import Path
from .offline_common import HERE, ROOT, SETTINGS, completed, read, original, output


def plan_gate():
    plan = read(HERE / 'comparison_plan.json')
    assert original.digest({k: v for k, v in plan.items() if k != 'identity_sha256'}) == plan['identity_sha256']
    for name, expected in plan['sources'].items():
        assert original.sha(ROOT / name) == expected, name
    offline = read(HERE / 'offline_plan.json')
    assert offline['identity_sha256'] == plan['offline_plan_sha256']
    return plan, offline


def csv_write(path, rows):
    with path.open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '' and os.environ.get('SLURM_JOB_ID')
    plan, offline = plan_gate()
    admissions, measurements, accounts = {}, {}, {}
    for setting in SETTINGS:
        proof = read(HERE / f'offline_{setting}_admission.json')
        assert proof['passed'] and proof['plan_sha256'] == offline['identity_sha256']
        accounts[setting] = completed(proof['CPU_job'])
        completed(proof['GPU_job'])
        gpu = read(output(setting) / 'GPU_result.json')
        assert original.sha(output(setting) / 'GPU_result.json') == proof['GPU_result_sha256']
        assert original.sha(gpu['metrics_path']) == gpu['metrics_sha256']
        assert proof['original20_all_existing_scalars_exact'] and proof['windows'] == 142 and proof['episodes'] == 71
        admissions[setting] = proof
        measurements[setting] = read(Path(gpu['metrics_path']))
    left, right = [measurements[s] for s in SETTINGS]
    assert [r['sample'] for r in left['samples']] == [r['sample'] for r in right['samples']]
    assert len(left['samples']) == 142
    counts = collections.Counter(r['sample'].split(':')[0] for r in left['samples'])
    assert len(counts) == 71 and set(counts.values()) == {2}
    import numpy as np
    destination = HERE / 'comparison_actual142'
    destination.mkdir(exist_ok=False)
    paired, summaries, tasks, episodes = [], [], [], []
    for metric in offline['reported_metrics']:
        field = metric[5:]
        valid = []
        for a, b in zip(left['samples'], right['samples']):
            assert a['task_index'] == b['task_index']
            assert (a[field] is None) == (b[field] is None)
            if a[field] is None:
                continue
            delta = b[field] - a[field]
            row = dict(metric=metric, sample=a['sample'], dataset_task_index=a['task_index'],
                episode=a['sample'].split(':')[0], moving_Memory=a[field], fixed_C0_Memory=b[field],
                fixed_minus_moving=delta)
            paired.append(row)
            valid.append(row)
        taskrows = []
        for task in range(10):
            group = [r for r in valid if r['dataset_task_index'] == task]
            assert group
            row = dict(metric=metric, dataset_task_index=task, windows=len(group),
                moving_Memory=float(np.mean([r['moving_Memory'] for r in group])),
                fixed_C0_Memory=float(np.mean([r['fixed_C0_Memory'] for r in group])))
            row['fixed_minus_moving'] = row['fixed_C0_Memory'] - row['moving_Memory']
            taskrows.append(row)
        tasks.extend(taskrows)
        for episode in sorted(counts):
            group = [r for r in valid if r['episode'] == episode]
            if not group:
                continue
            row = dict(metric=metric, episode=episode, dataset_task_index=group[0]['dataset_task_index'],
                valid_windows=len(group), moving_Memory=float(np.mean([r['moving_Memory'] for r in group])),
                fixed_C0_Memory=float(np.mean([r['fixed_C0_Memory'] for r in group])))
            row['fixed_minus_moving'] = row['fixed_C0_Memory'] - row['moving_Memory']
            episodes.append(row)
        for scope in ['window_micro', 'equal10_dataset_task_macro']:
            if scope == 'window_micro':
                a, b = left[metric], right[metric]
                assert a == float(np.mean([r['moving_Memory'] for r in valid]))
                assert b == float(np.mean([r['fixed_C0_Memory'] for r in valid]))
            else:
                a = float(np.mean([r['moving_Memory'] for r in taskrows]))
                b = float(np.mean([r['fixed_C0_Memory'] for r in taskrows]))
            summaries.append(dict(metric=metric, aggregation=scope, moving_Memory=a, fixed_C0_Memory=b,
                fixed_minus_moving=b-a, relative_percent=100*(b/a-1) if a else None,
                valid_windows=len(valid), episodes=len({r['episode'] for r in valid})))
    for filename, rows in [('paired_windows.csv', paired), ('paired_episodes.csv', episodes),
                           ('dataset_tasks.csv', tasks), ('summary.csv', summaries)]:
        csv_write(destination / filename, rows)
    # Figures are new assets; all sources, protocols, and original curves stay untouched.
    storage = read(ROOT / 'alignment/v6/storage.json')
    figures = Path(storage['assets_root']) / ('figures/v20_fixed_C0_target/validation71_CPU_' + os.environ['SLURM_JOB_ID'])
    figures.mkdir(parents=True, exist_ok=False)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    labels = ['Moving clean target', 'Fixed C0 target']
    colors = ['#d99b3f', '#4a8c9b']
    titles = ['Clean action FM', 'Photometric action FM', 'Official optical action FM',
              'Background action FM', 'Video FM', 'OWN-clean memory relative MSE']
    fig, axes = plt.subplots(2, 3, figsize=(11, 7))
    for ax, metric, title in zip(axes.flat, offline['reported_metrics'][:6], titles):
        values = [left[metric], right[metric]]
        ax.bar(labels, values, color=colors, width=.6)
        ax.set_title(title)
        ax.tick_params(axis='x', labelsize=8)
        ax.set_ylim(bottom=0)
        ax.grid(axis='y', alpha=.15)
    fig.suptitle('142 fixed windows / 71 held-out episodes; original20 reproduced exactly\nFixed5000 seed0 endpoints; offline losses are not control success')
    fig.tight_layout()
    for ext in ['png', 'pdf']:
        fig.savefig(figures / f'common_losses.{ext}', dpi=180, bbox_inches='tight')
    plt.close(fig)
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.8))
    for ax, metric, title in zip(axes.flat, offline['reported_metrics'][6:], ['Clean', 'Photometric', 'Official optical', 'Background']):
        ax.bar(labels, [left[metric], right[metric]], color=colors, width=.6)
        ax.set_title(title)
        ax.tick_params(axis='x', labelsize=7)
        ax.set_ylim(bottom=0)
        ax.grid(axis='y', alpha=.15)
    fig.suptitle('Common FIXED-C0 memory target; 142 windows / 71 episodes\nBaseline trained on moving targets; C0 is an additional diagnostic')
    fig.tight_layout()
    for ext in ['png', 'pdf']:
        fig.savefig(figures / f'fixed_C0_memory.{ext}', dpi=180, bbox_inches='tight')
    plt.close(fig)
    result = dict(status='completed_CPU_comparison_two_admitted5000_endpoints142_windows',
        checked_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(), CPU_job=os.environ['SLURM_JOB_ID'],
        comparison_plan_sha256=plan['identity_sha256'], offline_plan_sha256=offline['identity_sha256'],
        windows=142, episodes=71, endpoint_checkpoint_sha256={s: admissions[s]['checkpoint_sha256'] for s in SETTINGS},
        actual_endpoint_CPU_jobs={s: admissions[s]['CPU_job'] for s in SETTINGS},
        actual_endpoint_GPU_jobs={s: admissions[s]['GPU_job'] for s in SETTINGS},
        allocated_offline_model_GPU_seconds=sum(admissions[s]['allocated_GPU_seconds'] for s in SETTINGS),
        cost_scope='Separate validation71-model cohort; add once to native-data1001 and training/eval model cohorts.',
        summaries=summaries, figures=str(figures), source_admission_sha256={s: original.sha(HERE/f'offline_{s}_admission.json') for s in SETTINGS},
        new_training_updates=0, new_policy_rollouts=0, success_rate=None,
        AI_image_review='not_yet_inspected', human_reviews=0, goal_achieved=False,
        limitations='71 post-training held-out episodes; C0 saw libero_all. All142 includes original20; no extra independent demonstrations. '
                    'No interpolation into original learning curves. Dataset task IDs differ from policy IDs. '
                    'Loss differences do not prove policy robustness or identify a causal failure mechanism.')
    with (destination / 'summary.json').open('x') as stream:
        stream.write(json.dumps(result, indent=2) + '\n')
    table = '\n'.join(f"| {r['metric'][5:]} | {r['moving_Memory']:.8f} | {r['fixed_C0_Memory']:.8f} | {r['relative_percent']:+.2f}% |"
                      for r in summaries if r['aggregation'] == 'window_micro')
    report = ('# 71个验证episode的固定端点补测\n\n两个模型均为seed0、5,000步，已通过实际GPU完成与CPU终审；'
              '原20窗口所有已记录标量精确复现。以下是142窗口均值，不能拼入20窗口学习曲线。\n\n'
              '| 指标 | Moving-clean Memory | Fixed-C0 Memory | 相对差异 |\n|---|---:|---:|---:|\n' + table +
              '\n\n所有指标越低越好。另见CSV中的等10任务macro、逐episode与逐窗口配对；'
              '每个episode的两个窗口不是两个独立示范。教师C0见过libero_all，只有后训练保留了这些验证episode。\n\n'
              '这些是离线动作/视频/特征误差，不是OOD闭环成功率。本报告不据此改变checkpoint、超参数或已锁定40案例。'
              '基线实际训练目标为moving clean；额外C0误差只作共同诊断。\n\n'
              f"本补测两个GPU作业分配时间共{result['allocated_offline_model_GPU_seconds']}秒，"
              '与缓存1,001秒、原训练/闭环队列分别计费后再合计。所有原始结果与失败记录保持不变。\n')
    with (destination / 'report.md').open('x') as stream:
        stream.write(report)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
