"""Reused task-level sensitivity summaries for existing frozen DINOv3 dense patches."""
import csv
import json
import os
import subprocess
import numpy as np
os.environ.setdefault('MPLCONFIGDIR', '/tmp/researcher_v43_matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from v33.common import now, sha, write
from .probe import BASE, plan

METRICS = ['patch_cosine', 'pooled_feature_cosine', 'absolute_feature_relative_L2',
    'relation_Gram_MSE', 'RGB_RMSE_0to1', 'clean_temporal_change_norm',
    'delta_cosine_all_patches', 'delta_cosine_clean_top20', 'delta_error_over_clean_change',
    'absolute_error_over_same_clean_change', 'delta_to_absolute_error_ratio']


def main():
    identity = plan(); result_path = BASE / 'result.json'; result = json.loads(result_path.read_text())
    assert result['status'] == 'completed' and result['plan_sha256'] == identity['identity_sha256']
    assert sha(result['measurements']) == result['measurements_sha256']
    job = str(result['job'])
    raw = subprocess.check_output(['sacct', '-j', job, '-n', '-P',
        '--format=JobIDRaw,State,ExitCode,ElapsedRaw'], text=True, timeout=45)
    record = next(line.split('|') for line in raw.splitlines() if line.split('|')[0] == job)
    assert record[1:3] == ['COMPLETED', '0:0'], raw
    rows = list(csv.DictReader(open(result['measurements'])))
    assert len(rows) == 300
    categories = ['Light Conditions', 'Background Textures', 'Sensor Noise']
    task_rows, category_rows = [], []
    for category in categories:
        for view in ['both', 'external', 'wrist']:
            for task in range(10):
                selected = [r for r in rows if r['category'] == category and int(r['task_index']) == task
                    and (view == 'both' or r['camera'] == view)]
                assert len(selected) == (10 if view == 'both' else 5)
                value = dict(category=category, camera=view, task=task, measured_rows=len(selected),
                    valid_delta_rows=sum(bool(r.get('delta_error_over_clean_change')) for r in selected))
                for metric in METRICS:
                    measured = [float(r[metric]) for r in selected if r.get(metric)]
                    value[metric] = float(np.mean(measured)) if measured else None
                task_rows.append(value)
            selected = [r for r in task_rows if r['category'] == category and r['camera'] == view]
            value = dict(category=category, camera=view, independent_tasks=10,
                measured_view_time_rows=sum(r['measured_rows'] for r in selected),
                valid_delta_rows=sum(r['valid_delta_rows'] for r in selected))
            for metric in METRICS:
                measured = [r[metric] for r in selected if r[metric] is not None]
                value[metric] = float(np.mean(measured)) if measured else None
            value['tasks_delta_error_below_absolute_error'] = sum(
                r['delta_error_over_clean_change'] is not None and
                r['delta_error_over_clean_change'] < r['absolute_error_over_same_clean_change'] for r in selected)
            category_rows.append(value)
    output = BASE / 'probe_results'
    for filename, values in [('per_task', task_rows), ('per_category', category_rows)]:
        with (output / (filename + '.csv')).open('w') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(values[0])); writer.writeheader(); writer.writerows(values)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), layout='constrained')
    labels = ['Lighting', 'Background', 'Sensor']
    chosen = [next(r for r in category_rows if r['category'] == c and r['camera'] == 'both') for c in categories]
    axes[0].bar(range(3), [r['patch_cosine'] for r in chosen], color='#64748b', width=.6)
    axes[0].set(xticks=range(3), xticklabels=labels, ylim=(0, 1), ylabel='Mean patch cosine', title='Absolute teacher features')
    for i, row in enumerate(chosen):
        axes[1].bar(i-.17, row['absolute_error_over_same_clean_change'], width=.32, color='#64748b', label='Absolute error' if i == 0 else None)
        axes[1].bar(i+.17, row['delta_error_over_clean_change'], width=.32, color='#2563eb', label='Temporal-delta error' if i == 0 else None)
    axes[1].set(xticks=range(3), xticklabels=labels, ylabel='Error / same clean temporal-change norm', title='Same denominator for both errors')
    axes[1].legend(fontsize=8)
    for axis in axes: axis.spines[['top', 'right']].set_visible(False)
    fig.suptitle('Frozen DINOv3 patch ·10 tasks /30 same-state pairs ·5 correlated times /2 cameras ·no policy', fontsize=9)
    for ext in ['png', 'pdf']: fig.savefig(output / ('teacher_sensitivity.' + ext), dpi=160)
    plt.close(fig)
    summary = dict(status='completed', utc=now(), plan_sha256=identity['identity_sha256'],
        result_sha256=sha(result_path), categories=category_rows, allocated_GPU_seconds=int(record[3]),
        allocated_GPU_hours=int(record[3])/3600, independent_tasks=10, paired_sources=30,
        view_time_rows_not_independent_demonstrations=True, new_training_updates=0, new_rollouts=0,
        no_semantic_accuracy_or_control_benefit_claim=True, no_automatic_policy_training=True)
    write(output / 'summary.json', summary); write(BASE / 'analysis_completed.json', dict(status='completed', utc=now(),
        summary=str((output / 'summary.json').resolve()), summary_sha256=sha(output / 'summary.json')))
    lines = ['# 冻结DINOv3 patch的同状态视觉敏感性', '',
        '复用v4旧开发集30对精确同状态RGB，10任务×3扰动，每对5个相关时刻/2相机。没有重新渲染或策略rollout，没有训练更新。', '',
        '| 扰动 | patch cosine | 绝对误差/clean动态 | 增量误差/同一clean动态 | 增量误差更小的任务 |', '|---|---:|---:|---:|---:|']
    for row in chosen:
        lines.append(f"| {row['category']} | {row['patch_cosine']:.4f} | {row['absolute_error_over_same_clean_change']:.4f} | {row['delta_error_over_clean_change']:.4f} | {row['tasks_delta_error_below_absolute_error']}/10 |")
    lines += ['', '两种误差使用同一个clean真实时间变化范数归一化。零clean变化的delta指标记unavailable；原始行和缺失数保留。绝对/增量cosine目标不同，不能直接按数值横向排名。top20仅由clean变化选择，不称对象前景分割。', '',
        '这些是特征敏感性描述，不是语义准确率、动作收益或因果证明；teacher更稳定也不保证策略使用了信息。本报告不自动触发新训练，Plus图像与特征全部隔离于训练cache。', '',
        '[图](probe_results/teacher_sensitivity.png) · [全部300行](probe_results/measurements.csv) · [按任务](probe_results/per_task.csv) · [完整统计/费用](probe_results/summary.json)', '']
    (BASE / 'findings.md').write_text('\n'.join(lines))


if __name__ == '__main__':
    main()
