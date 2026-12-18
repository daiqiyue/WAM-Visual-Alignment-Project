"""Join completed evidence without rerunning policies or overwriting old reports."""
import csv
import json
import os
from pathlib import Path
import re
import subprocess

import numpy as np

os.environ.setdefault('MPLCONFIGDIR', '/tmp/researcher_v35_matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from v33.common import ROOT, SHARED, now, sha, write
from v33.analyze import csv_file
from v34.analyze_evaluation import paired_comparison
from v34 import safe_storage

BASE = ROOT / 'alignment/v35'
MAIN = ROOT / 'alignment/v34'
ARMS = ['baseline', 'patch', 'relation', 'cross_view', 'temporal_stage', 'weighted', 'projected']
LABELS = ['No alignment', 'Theia patch', 'Relations', 'Cross-view', 'Temporal stages', 'Weighted patch', 'Projected cross-view']
COLORS = ['#475569', '#ea580c', '#dc2626', '#0891b2', '#65a30d', '#a16207', '#7c3aed']
CATEGORIES = ['Clean', 'Light Conditions', 'Background Textures', 'Sensor Noise', 'OOD']


def read_csv(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def main():
    six = json.loads((MAIN / 'results/summary.json').read_text())
    one = json.loads((BASE / 'completion.json').read_text())
    assert six['status'] == one['status'] == 'completed'
    assert six['valid_rollouts'] == 840 and one['new_rollouts'] == 140 and one['reused_control_rollouts'] == 420
    evidence = {}
    manifest = json.loads((MAIN / 'results/artifact_hashes.json').read_text())
    for filename, expected in manifest.items():
        path = MAIN / 'results' / filename
        assert sha(path) == expected
        evidence[str(path)] = expected
    for filename, expected in one['evidence'].items():
        assert sha(filename) == expected, filename
        evidence[filename] = expected
    old = read_csv(MAIN / 'results/rollouts.csv')
    candidate = read_csv(BASE / 'results/rollouts.csv')
    lookup = {(r['arm'], r['case_id']): r for r in old}
    fields = ['success', 'steps', 'metadata', 'checkpoint_sha256', 'protocol_sha256',
              'task_index', 'category', 'init_state_id', 'policy_seed']
    for row in candidate:
        if row['arm'] != 'projected':
            assert all(row[field] == lookup[(row['arm'], row['case_id'])][field] for field in fields)
    rows = [dict(row) for row in old] + [dict(row) for row in candidate if row['arm'] == 'projected']
    assert len(rows) == len({(r['arm'], r['case_id']) for r in rows}) == 980
    for row in rows:
        row['success'], row['task_index'] = int(row['success']), int(row['task_index'])
    cases = {r['case_id'] for r in rows if r['arm'] == 'baseline'}
    assert all({r['case_id'] for r in rows if r['arm'] == arm} == cases for arm in ARMS)
    totals = []
    for arm in ARMS:
        for category in CATEGORIES:
            selected = [r for r in rows if r['arm'] == arm and
                        (r['category'] == category or category == 'OOD' and r['suite'] != 'clean')]
            expected = 20 if category == 'Clean' else 120 if category == 'OOD' else 40
            assert len(selected) == expected
            successes = sum(r['success'] for r in selected)
            totals.append(dict(arm=arm, category=category, successes=successes, trials=expected,
                               percent=100 * successes / expected))
    resamples = np.random.default_rng(20261112).integers(0, 10, size=(10000, 10))
    comparisons = [(arm, 'baseline') for arm in ARMS if arm != 'baseline']
    comparisons += [(arm, 'patch') for arm in ARMS if arm not in ['baseline', 'patch']]
    comparisons += [('projected', 'cross_view')]
    pairs = [paired_comparison(rows, arm, control, category, resamples)
             for arm, control in comparisons for category in CATEGORIES]
    evaluation_ids = set()
    for arm in ARMS:
        home = BASE if arm == 'projected' else MAIN
        for shard in range(7):
            state = json.loads((home / f'evaluation/{arm}/shard{shard}/status.json').read_text())
            assert state['status'] == 'completed' and state['completed_trials'] == 20
            evaluation_ids.add(str(state['job_id']))
    assert len(evaluation_ids) == 49
    cost = json.loads((MAIN / 'gpu_accounting.json').read_text())
    v34_ids = {str(r['job_id']) for r in cost['jobs']}
    v35_ids = {str(r['job']) for r in one['gpu_cost']}
    assert not v34_ids.intersection(v35_ids)
    ids = v34_ids | v35_ids | evaluation_ids
    raw = subprocess.check_output(['sacct', '-j', ','.join(sorted(ids)), '-n', '-P',
        '--format=JobIDRaw,State,ExitCode,ElapsedRaw,AllocTRES%250,NodeList%80'], text=True)
    accounting = {p[0]: p[1:] for line in raw.splitlines() if (p := line.split('|'))[0] in ids}
    assert set(accounting) == ids
    assert all(accounting[job][:2] == ['COMPLETED', '0:0'] for job in evaluation_ids)
    costs = []
    for job in sorted(ids):
        state, exit_code, seconds, allocation, node = accounting[job][:5]
        assert state.split()[0] not in ['PENDING', 'RUNNING', 'COMPLETING']
        match = re.search(r'(?:^|,)gres/gpu=(\d+)', allocation)
        gpus = int(match.group(1)) if match else 0
        costs.append(dict(job=job, stage='v34' if job in v34_ids else 'v35', state=state,
            exit_code=exit_code, seconds=int(seconds), gpus=gpus, gpu_hours=gpus * int(seconds) / 3600, node=node))
    safe_storage.BASE = BASE
    usage = safe_storage.storage_check(10_000_000)
    output = SHARED / 'assets/cosmos_visual_alignment/v35_action_prioritized_alignment/all_seven_report'
    output.mkdir(parents=True, exist_ok=True)
    alias = BASE / 'all_seven_results'
    if not alias.exists():
        alias.symlink_to(output, target_is_directory=True)
    for name, values in [('success_rates', totals), ('paired_comparisons', pairs), ('gpu_cost', costs)]:
        csv_file(output / f'{name}.csv', values)
    # Keep one normalized schema for all unique cases, rather than count reused controls twice.
    normalized = [{key: row[key] for key in ['arm', 'case_id', 'task_index', 'category', 'suite',
        'success', 'steps', 'metadata', 'checkpoint_sha256', 'protocol_sha256']} for row in rows]
    csv_file(output / 'rollouts.csv', normalized)
    figure, axes = plt.subplots(1, 4, figsize=(15, 4.3), sharey=True, layout='constrained')
    for axis, category, title in zip(axes, CATEGORIES[:4], ['Clean', 'Lighting', 'Background', 'Sensor noise']):
        values = [next(r['percent'] for r in totals if r['arm'] == arm and r['category'] == category) for arm in ARMS]
        bars = axis.bar(range(7), values, color=COLORS)
        axis.bar_label(bars, labels=[f'{x:.1f}' for x in values], fontsize=7, padding=2)
        axis.set_xticks(range(7), LABELS, rotation=55, ha='right', fontsize=7)
        axis.set_ylim(0, 110)
        axis.set_title(title)
        axis.spines[['top', 'right']].set_visible(False)
    axes[0].set_ylabel('Success rate (%)')
    figure.suptitle('20k clean LIBERO-10 updates · one seed · exposed LIBERO-Plus visual subset', fontsize=11)
    for suffix in ['png', 'pdf']:
        figure.savefig(output / f'success_rates.{suffix}', dpi=180)
    plt.close(figure)
    report = dict(status='completed', utc=now(), unique_rollouts=980, completed_evaluation_jobs=49,
        totals=totals, paired=pairs, fresh_terminal_accounting=costs,
        stage_gpu_hours=sum(r['gpu_hours'] for r in costs), shared_usage=usage,
        source_evidence=evidence, script_sha256=sha(__file__), additional_training=0, additional_rollouts=0,
        cost_scope='v34/v35 new allocations including failures and diagnostics; excludes reused historical first2k training and v36',
        limitations=['one training seed', 'exposed visual development subset, not full LIBERO-Plus',
                     'bootstrap does not estimate training-seed variance or adjust multiple comparisons',
                     'released C0 saw libero_all', 'posttraining clean LIBERO-10 only'],
        research_goal_achieved=False)
    write(output / 'completion.json', report)
    text = ['# 七个 20,000 步模型的完整结果', '',
        '复用上一轮逐案例核验与原始结果，没有重新运行模型。合并去重后为 980 条有效 rollout，49 个有效评测作业现均核实为 COMPLETED 0:0。', '',
        '| 设置 | Clean | 光照 | 背景 | 传感器 | OOD |', '|---|---|---|---|---|---|']
    for arm, label in zip(ARMS, LABELS):
        cells = []
        for category in CATEGORIES:
            row = next(r for r in totals if r['arm'] == arm and r['category'] == category)
            cells.append(f'{row["percent"]:.1f}% ({row["successes"]}/{row["trials"]})')
        text.append('| ' + ' | '.join([label, *cells]) + ' |')
    text += ['', '时间阶段是本次 OOD 数值最高的设置，但相对无对齐仅 7 个新增成功、5 个新增失败，净 +2/120。探索性任务 bootstrap 区间为 −5.00 至 +9.17 pp；clean 同时少 1/20。不能据此确认稳定收益，也不能把 clean 下降造成的差距缩小当作成功。', '',
        '时间阶段相对 Theia 对照净 +8/120，说明该附加目标可能修复部分 Theia 对照的退化；它仍没有稳定超过更强的无对齐对照。梯度投影相对原跨视角净 −3/120，虽然离线动作 loss 更低，闭环仍未改善。', '',
        f'本阶段新分配成本为 {report["stage_gpu_hours"]:.3f} GPU 小时，包含失败与诊断；不含复用模型历史前 2k 的训练成本，也不含下一阶段。统计并非纯优化器运算时间。', '',
        '这些是一个训练 seed、已暴露的 LIBERO-10/Long 对应视觉开发子集。它们不是完整 LIBERO-Plus 或未见正式测试。发布 C0 见过 libero_all；本轮后训练只使用 clean LIBERO-10。', '',
        '当前目标尚未达到。继续延长原有对齐训练缺少支持；下一项先检验动作是否能利用当前语义特征，比较直接冻结 Theia 与蒸馏特征的同结构读取路径。教师、损失权重、原动作模块和学习率不同时修改，先通过只读资格与恢复测试再训练。', '',
        '[七模型成功率图](all_seven_results/success_rates.png) · [逐案例](all_seven_results/rollouts.csv) · [配对比较](all_seven_results/paired_comparisons.csv) · [实际费用](all_seven_results/gpu_cost.csv) · [完整证据](all_seven_results/completion.json)', '']
    (BASE / 'all_seven_findings.md').write_text('\n'.join(text))
    print(json.dumps(dict(status='completed', unique_rollouts=980, stage_gpu_hours=report['stage_gpu_hours'])), flush=True)


if __name__ == '__main__':
    main()
