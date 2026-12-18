"""Plot every audited outcome, preserve losses, counts, case IDs and video sources."""
import csv
import datetime
import json
import os
from pathlib import Path

import numpy as np
from .common import ROOT, BASE, HERE, ORDER, LABELS, COLORS, GROUPS, gate, read, sha


def write_csv(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '' and os.environ.get('SLURM_JOB_ID')
    training, evaluation, plan = gate(); target = HERE / 'summary.json'; assert not target.exists()
    parent_path = BASE / 'evaluation/summary.json'; parent = read(parent_path)
    assert parent['status'] == 'completed80_new_plus80_reused_valid_seed0_factorial_rollouts'
    assert parent['new_valid_trials'] == parent['reused_valid_trials'] == 80 and parent['training_seed'] == 0
    assert parent['evaluation_source_sha256'] == evaluation['identity_sha256']
    for name, expected in parent['metadata_sha256'].items():
        assert sha(name) == expected, name
    with (BASE / 'evaluation/by_case.csv').open() as f:
        original = list(csv.DictReader(f))
    assert len(original) == 160
    mapping = read(HERE / 'case_mapping.json')['cases']; lookup = {r['case_id']: r for r in mapping}
    rows = []
    for row in original:
        spec = lookup[row['case_id']]; assert row['success'] in ['True', 'False']
        assert row['model'] in ORDER and int(row['training_seed']) == 0
        assert row['category'] == spec['category'] and row['base_task_name'] == spec['base_task_name']
        value = dict(spec); value.update(row); value['success'] = row['success'] == 'True'; value['steps'] = int(row['steps']); rows.append(value)
    matrix = {(r['model'], r['case_id']): r for r in rows}; assert len(matrix) == 160
    rates = parent['summary']
    def rate(mode, group):
        value = next(r for r in rates if r['model'] == mode and r['group'] == group)
        expected = [r for r in rows if r['model'] == mode and (r['suite'] == 'plus' if group == 'OOD' else r['category'] == training['category_display_map'][group])]
        assert value['trials'] == len(expected) and value['successes'] == sum(r['success'] for r in expected)
        assert value['trials'] == (30 if group == 'OOD' else 10)
        return value
    for mode in ORDER:
        for group in GROUPS:
            rate(mode, group)
    per_task = []
    for mode in ORDER:
        for task in range(10):
            part = [r for r in rows if r['model'] == mode and r['task_index'] == str(task)]
            assert len(part) == 4
            clean = [r for r in part if r['suite'] == 'clean']; ood = [r for r in part if r['suite'] == 'plus']
            per_task.append(dict(model=mode, task_index=task, base_task_name=part[0]['base_task_name'],
                                 clean_success=int(clean[0]['success']), clean_cases=1, OOD_successes=sum(r['success'] for r in ood), OOD_cases=3,
                                 note='One case per category, not a precise per-task success-rate estimate'))
    failures = [r for r in rows if not r['success']]
    assert all(r['steps'] == 520 and r['termination_reason'] == '520_step_limit' for r in failures)
    common = [r for r in mapping if r['suite'] == 'plus' and all(not matrix[m, r['case_id']]['success'] for m in ORDER)]
    context = []
    for mode in ORDER:
        clean = rate(mode, 'Clean'); ood = rate(mode, 'OOD')
        context.append(dict(model=mode, clean_minus_OOD_pp=100 * (clean['rate'] - ood['rate']),
                            clean_successes=clean['successes'], clean_trials=10, OOD_successes=ood['successes'], OOD_trials=30))
    costs_and_limits = dict(total_new_v18_GPU_seconds=parent['total_new_v18_GPU_seconds'],
                           reused_v16_GPU_seconds_separate=parent['reused_v16_GPU_seconds_separate'],
                           online_external_teacher=False, system_difference='Training projector participates in shared global clip1; not a single-loss causal proof')
    inference = []
    for mode in ORDER:
        version = 'v16' if mode.startswith('native_official_') else 'v18'
        status_path = ROOT / 'alignment' / version / 'outputs/native_eval5000_attempt0' / mode / 'seed0/status.json'
        status = read(status_path); latency = status.get('neural_chunk_latency_seconds', {})
        inference.append(dict(model=mode, status_sha256=sha(status_path),
                              median_native_chunk_seconds=latency.get('median'), recorded_chunks=latency.get('count'),
                              parent_policy_peak_allocated_bytes=status.get('parent_policy_peak_allocated_bytes'),
                              scope=latency.get('scope', 'unavailable; not inferred from other models'), online_external_teacher=False))
    write_csv(HERE / 'by_case_with_perturbations.csv', rows); write_csv(HERE / 'per_task_outcomes.csv', per_task)
    write_csv(HERE / 'clean_OOD_gaps.csv', context); write_csv(HERE / 'inference_performance.csv', inference)
    storage = read(ROOT / 'alignment/v6/storage.json')
    figures = Path(storage['assets_root']) / 'figures/v18_current_theia/completed_seed0'
    figures.mkdir(parents=True, exist_ok=False)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, groups in zip(axes, [['Clean', 'OOD'], ['Light', 'Background', 'Sensor']]):
        x = np.arange(len(groups)); width = .19
        for index, (mode, label, color) in enumerate(zip(ORDER, LABELS, COLORS)):
            values = [100 * rate(mode, group)['rate'] for group in groups]
            bars = ax.bar(x + (index - 1.5) * width, values, width, label=label, color=color)
            ax.bar_label(bars, labels=[f'{v:.0f}%' for v in values], padding=3, fontsize=8)
        ax.set_xticks(x, groups); ax.set_ylim(0, 113); ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_ylabel('Success rate (%)'); ax.spines[['top', 'right']].set_visible(False); ax.grid(axis='y', alpha=.15); ax.set_axisbelow(True)
    handles, labels = axes[0].get_legend_handles_labels(); fig.legend(handles, labels, loc='upper center', ncol=4, frameon=False)
    fig.text(.5, .01, 'Fixed 5,000 updates, seed 0; exposed development subset. Clean 10 / OOD 30 cases per model; 10 per perturbation category.', ha='center', fontsize=9)
    fig.tight_layout(rect=[0, .05, 1, .89])
    for extension in ['png', 'pdf']:
        fig.savefig(figures / f'success_rates.{extension}', dpi=180, bbox_inches='tight')
    plt.close(fig)
    ordered = sorted(mapping, key=lambda r: (r['task_index'], GROUPS.index(next(k for k, v in training['category_display_map'].items() if v == r['category']))))
    data = np.array([[int(matrix[m, r['case_id']]['success']) for m in ORDER] for r in ordered])
    fig, ax = plt.subplots(figsize=(8, 14))
    ax.imshow(data, aspect='auto', cmap=ListedColormap(['#cc7777', '#5d9d7b']), vmin=0, vmax=1)
    ax.set_xticks(range(4), LABELS); ax.xaxis.tick_top(); ax.tick_params(axis='x', labelsize=9)
    text = []
    for r in ordered:
        group = next(k for k, v in training['category_display_map'].items() if v == r['category'])
        text.append(f'T{r["task_index"]:02d}  {group:<10}  {r["case_id"]}')
    ax.set_yticks(range(40), text, fontsize=8)
    for y in range(40):
        for x in range(4):
            ax.text(x, y, str(data[y, x]), ha='center', va='center', fontsize=9, color='white')
    for boundary in [3.5, 7.5, 11.5, 15.5, 19.5, 23.5, 27.5, 31.5, 35.5]:
        ax.axhline(boundary, color='white', lw=1.5)
    ax.set_title('Every fixed development case: 1 = success, 0 = true step-limit failure', pad=30, fontsize=10)
    fig.tight_layout()
    for extension in ['png', 'pdf']:
        fig.savefig(figures / f'all_case_outcomes.{extension}', dpi=180, bbox_inches='tight')
    plt.close(fig)
    result = dict(status='completed_read_only_CPU_post_analysis', CPU_job=os.environ['SLURM_JOB_ID'],
                  checked_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(), plan_sha256=plan['identity_sha256'],
                  primary_summary_sha256=sha(parent_path), new_valid_trials=80, reused_valid_trials=80, training_seed=0,
                  unique_task_init_groups=10, policy_failures=len(failures), infrastructure_failures_in_valid_table=0,
                  common_OOD_failure_case_ids=[r['case_id'] for r in common], clean_OOD_gaps=context,
                  inference_performance=inference, accounting=costs_and_limits, figures=str(figures),
                  figure_sha256={str(p): sha(p) for p in sorted(figures.iterdir())},
                  AI_visual_review='pending actual inspection', human_reviews=0, new_GPU_jobs=0, new_rollouts=0,
                  no_final_or_reserved=True, goal_achieved=False,
                  limits='No automatic goal-completion, significance, new training, tuning or reserved tests inferred from this one-seed exposed-subset analysis.')
    target.write_text(json.dumps(result, indent=2) + '\n')
    lines = ['# v18：四设置的实际闭环比较', '', '| 设置 | Clean | OOD | Light | Background | Sensor |', '|---|---:|---:|---:|---:|---:|']
    for mode, label in zip(ORDER, LABELS):
        cells = [f'{rate(mode, g)["successes"]}/{rate(mode, g)["trials"]} ({100*rate(mode,g)["rate"]:.1f}%)' for g in GROUPS]
        lines.append('| ' + label + ' | ' + ' | '.join(cells) + ' |')
    lines += ['', '80条新执行＋80条原样复用，共四个设置，但只有一个training seed。同一case起点和RNG规则配对，执行后状态自然分歧。各task/category只有一个case，不能把1/1当稳定任务成功率。',
              '', 'OOD各类别都是10个case，所以这里micro与三类macro数值相同；不外推到完整LIBERO-Plus，也不与v3的不同分母/正式表格混合。',
              '', '## 对齐因素的全部配对差别', '', '| 对比 | 分组 | 差值pp | gains | losses |', '|---|---|---:|---|---|']
    for d in parent['paired_differences']:
        lines.append(f'| {d["comparison_factor"]} | {d["group"]} | {d["difference_pp"]:+.2f} | {", ".join(d["gains"]) or "none"} | {", ".join(d["losses"]) or "none"} |')
    lines += ['', f'四设置共同失败的OOD案例：{", ".join(result["common_OOD_failure_case_ids"]) or "none"}。全部视频路径与原始Plus编号见by_case_with_perturbations.csv，未只挑失败或成功录像。',
              '', f'表内策略失败{len(failures)}次，全部是真实520步上限。有效表格基础设施错误0；这不删除任何其他作业排错记录。',
              '', '原始成功数、失败数和两种方向的改变优先；描述性task组区间复用主报告，不追加显著性试验。Theia预测头训练参与global clip，改编之间不应作单一loss的严格因果归因。教师只在离线/训练使用，执行前预测头移除。',
              '', 'v3 final已经暴露且保持不变；140预留未运行。本报告不自动决定续训或打开预留。',
              '', f'本轮新v18 GPU分配时间{parent["total_new_v18_GPU_seconds"]}秒，旧v16复用费用{parent["reused_v16_GPU_seconds_separate"]}秒另列；逐作业记录见主summary。推理延迟和显存为实际native policy统计，见inference_performance.csv。',
              '', f'![Success rates]({figures}/success_rates.png)', '', f'![Every case]({figures}/all_case_outcomes.png)']
    (HERE / 'report.md').write_text('\n'.join(lines) + '\n')
    print(json.dumps({k: v for k, v in result.items() if k not in ['figure_sha256', 'inference_performance']}, indent=2))


if __name__ == '__main__':
    main()
