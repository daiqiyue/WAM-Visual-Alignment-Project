"""CPU figures/report, admitted only after all prelocked development pairs pass."""
import collections
import csv
import hashlib
import json
import re
from pathlib import Path
import subprocess

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

BASE = Path(__file__).resolve().parent
TRAIN = BASE.parent
ROOT = BASE.parents[2]
MODES = ['augmentation_only', 'memory_consistency']
LABELS = ['No consistency', 'Memory consistency']
COLORS = ['#888888', '#3182bd']
GROUPS = ['clean', 'plus', 'Light Conditions', 'Background Textures', 'Sensor Noise']
RECIPES = ['v8_original', 'v9_coverage']


def read(path):
    return json.loads(path.read_text())


def csv_rows(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def validate_table(rows):
    """Reject partial/miscounted cells instead of presenting them as final rates."""
    lookup = {(r['recipe'], r['mode'], r['group']): r for r in rows}
    assert len(rows) == len(lookup) == 20
    for recipe in RECIPES:
        for mode in MODES:
            for group in GROUPS:
                row = lookup[recipe, mode, group]
                n = 30 if group == 'plus' else 10
                assert int(row['completed']) == int(row['planned']) == n
                assert 0 <= int(row['successes']) <= n
                assert abs(float(row['success_rate']) - int(row['successes']) / n) < 1e-12
    return lookup


def scheduler_cost(job):
    """Accounting may be unavailable; never substitute a requested limit as usage."""
    assert str(job).isdigit()
    try:
        result = subprocess.run(
            ['sacct', '-j', str(job), '--format=JobIDRaw,State,ElapsedRaw,ExitCode', '-n', '-P'],
            check=True, capture_output=True, text=True, timeout=20)
        row = next(line.split('|') for line in result.stdout.splitlines()
                   if line.startswith(str(job) + '|'))
        assert row[1] in ['COMPLETED', 'TIMEOUT', 'FAILED', 'CANCELLED', 'OUT_OF_MEMORY']
        return dict(job_id=job, state=row[1], GPU_seconds=int(row[2]),
                    exit_code=row[3], raw_sacct=result.stdout)
    except Exception as error:
        return dict(job_id=job, GPU_seconds=None, state='unavailable', error=repr(error))


def sensor_breakdown(records, cases, audit):
    """Reuse the pinned sensor mapping; a missing family has no measured rate."""
    families = list(audit['noise_mapping'].values())
    mapping = {}
    for case in cases:
        if case['suite'] != 'plus' or case['category'] != 'Sensor Noise':
            continue
        match = re.search(r'_noise_(\d+)$', case['spec']['name'])
        assert match, case['case_id']
        noise_id = int(match.group(1))
        family = [value for interval, value in audit['noise_mapping'].items()
                  if int(interval.split('-')[0]) <= noise_id <= int(interval.split('-')[1])]
        assert len(family) == 1
        mapping[case['case_id']] = family[0]
    assert len(mapping) == 10
    rows = []
    recipes = sorted({r['recipe'] for r in records})
    for recipe in recipes:
        for mode in MODES:
            for family in families:
                ids = {key for key, value in mapping.items() if value == family}
                selected = [r for r in records if r['recipe'] == recipe and r['mode'] == mode
                            and r['case_id'] in ids and r['status'] == 'completed']
                assert len({r['case_id'] for r in selected}) == len(selected)
                assert len(selected) <= len(ids)
                assert all(r['success'] in [True, False, 'True', 'False'] for r in selected)
                n = len(selected)
                successes = sum(r['success'] is True or r['success'] == 'True' for r in selected) if n else None
                rows.append(dict(recipe=recipe, mode=mode, family=family,
                    completed=n, planned=len(ids), successes=successes,
                    success_rate=successes/n if n else None,
                    status='not_in_protocol' if not ids else 'completed' if n == len(ids) else 'partial'))
    return rows


def main():
    comparison = read(BASE / 'evidence/recipe_comparison.json')
    cohort = read(BASE / 'evidence/closedloop_summary.json')
    if not (comparison['status'] == cohort['status'] == 'completed' and
            comparison['new_v9_trials'] == comparison['verified_cross_recipe_pairs'] == 80 and
            cohort['valid'] == cohort['planned'] == 80 and
            cohort['initial_pairing_verified'] == cohort['expected_pairs'] == 40):
        result = dict(status='not_run_incomplete_results_or_pairing', comparison=comparison,
                      cohort=cohort, new_policy_runs=0)
        (BASE / 'evidence/completed_report_gate.json').write_text(json.dumps(result, indent=2)+'\n')
        print(json.dumps(dict(status=result['status'])))
        return
    source = BASE / 'recipe_success_summary.csv'
    lookup = validate_table(csv_rows(source))
    raw = csv_rows(BASE / 'closedloop_by_case.csv')
    pairs = csv_rows(BASE / 'closedloop_paired_cases.csv')
    cross = csv_rows(BASE / 'recipe_comparison_pairs.csv')
    assert len(raw) == 80 and len(pairs) == 40 and len(cross) == 80
    assert all(r['status'] == 'completed' and r['reset_RNG_action_trace_verified'] == 'True' for r in raw)
    assert all(r['initial_physics_exact'] == r['initial_input_exact'] == 'True' for r in pairs)
    assert all(r['initial_physics_exact'] == r['initial_inputs_exact'] == 'True' for r in cross)
    sensor_audit_path = ROOT/'alignment/v8/evidence/sensor_coverage_audit.json'
    sensor_audit = read(sensor_audit_path)
    assert hashlib.sha256((ROOT/sensor_audit['source']).read_bytes()).hexdigest() == sensor_audit['source_sha256']
    cases = read(BASE/'evidence/control2000_plan.json')['cases']
    sensor_rows = sensor_breakdown(csv_rows(BASE/'recipe_comparison_by_case.csv'), cases, sensor_audit)
    assert len(sensor_rows) == 20
    sensor_csv = BASE/'sensor_family_success_summary.csv'
    with sensor_csv.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(sensor_rows[0]))
        writer.writeheader()
        writer.writerows(sensor_rows)
    config = read(ROOT / 'alignment/v6/storage.json')
    destination = Path(config['assets_root']) / 'generated_data/alignment/v9/figures'
    destination.mkdir(parents=True, exist_ok=True)
    alias = TRAIN / 'figures'
    if alias.is_symlink():
        assert alias.resolve() == destination.resolve()
    else:
        assert not alias.exists()
        alias.symlink_to(destination, target_is_directory=True)
    plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False})
    files = {}

    def finish(fig, stem):
        fig.tight_layout()
        for ext in ['png', 'pdf']:
            path = destination / f'{stem}.{ext}'
            assert not path.exists(), 'Preserve previous completed snapshots: ' + str(path)
            fig.savefig(path, dpi=180, bbox_inches='tight')
            files[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        plt.close(fig)

    def style(ax):
        ax.set_ylim(0, 112)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_ylabel('Success rate (%)')
        ax.grid(axis='y', alpha=.2)
        ax.set_axisbelow(True)

    def bars(ax, xs, ys, offset, label, color):
        group = ax.bar(xs + offset, ys, width=.32, label=label, color=color)
        ax.bar_label(group, labels=[f'{round(y, 1):g}%' for y in ys], padding=3, fontsize=9)

    fig, axes = plt.subplots(1, 2, figsize=(9, 4.1), sharey=True)
    for ax, group, title in zip(axes, ['clean', 'plus'], ['Clean', 'OOD overall']):
        for j, (mode, label, color) in enumerate(zip(MODES, LABELS, COLORS)):
            ys = [100 * float(lookup[recipe, mode, group]['success_rate']) for recipe in RECIPES]
            bars(ax, np.arange(2), ys, (j-.5)*.34, label, color)
        ax.set_xticks([0, 1], ['Original augmentation', 'Expanded coverage'])
        ax.set_title(title)
        style(ax)
    axes[1].set_ylabel('')
    axes[0].legend(loc='upper center', bbox_to_anchor=(1.1, 1.29), ncol=2, frameon=False, fontsize=10)
    fig.suptitle('Same 2,000-update budget | Single-seed exposed development subset', fontsize=10, y=-.015)
    finish(fig, 'success_rate_recipe_comparison2000')

    fig, ax = plt.subplots(figsize=(9.4, 4.2))
    selected = ['clean', 'Light Conditions', 'Background Textures', 'Sensor Noise', 'plus']
    for j, (mode, label, color) in enumerate(zip(MODES, LABELS, COLORS)):
        ys = [100*float(lookup['v9_coverage', mode, group]['success_rate']) for group in selected]
        bars(ax, np.arange(5), ys, (j-.5)*.34, label, color)
    ax.set_xticks(np.arange(5), ['Clean', 'Lighting', 'Background', 'Sensor noise', 'OOD overall'])
    style(ax)
    ax.legend(loc='upper center', bbox_to_anchor=(.5, 1.27), ncol=2, frameon=False)
    fig.suptitle('Expanded-coverage augmentation | 2,000 updates | Development subset', fontsize=10, y=-.015)
    finish(fig, 'success_rate_matched2000')

    gate = read(BASE / 'evidence/evaluation_gate.json')
    accounting = scheduler_cost(gate['job_id'])
    training = read(BASE / 'evidence/completed_training_audit.json')
    smoke_seconds = read(TRAIN / 'evidence/pilot_admission.json')['actual_smoke_GPU_seconds']
    total = (smoke_seconds + training['training_GPU_seconds'] + accounting['GPU_seconds']
             if accounting['GPU_seconds'] is not None else None)
    if total is not None:
        assert total <= 18000, 'Actual GPU cost exceeds predeclared cohort cap; report separately'
    costs = dict(smoke_GPU_seconds=smoke_seconds, training_GPU_seconds=training['training_GPU_seconds'],
                 evaluation=accounting, total_v9_GPU_seconds=total,
                 previous_v8_GPU_seconds=25505, previous_cost_not_reset=True)
    (BASE / 'evidence/completed_job_accounting.json').write_text(json.dumps(costs, indent=2)+'\n')
    failures = collections.Counter(r['termination_reason'] for r in raw if r['success'] == 'False')
    sources = [source, BASE/'evidence/recipe_comparison.json', BASE/'evidence/closedloop_summary.json',
               BASE/'evidence/control2000_plan.json', BASE/'closedloop_by_case.csv',
               BASE/'closedloop_paired_cases.csv', BASE/'recipe_comparison_pairs.csv',
               sensor_audit_path, sensor_csv, Path(__file__)]
    proof = dict(status='completed_actual_results_only',
                 source_sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
                 figures_sha256=files, new_v9_trials=80, reused_v8_trials=80,
                 within_v9_pairs=40, cross_recipe_pairs=80, policy_failures=dict(failures),
                 human_reviews=0, new_policy_runs=0, fractions_displayed=False,
                 scope='single-seed exposed development; not full LIBERO-Plus or unseen final')
    (BASE/'evidence/completed_success_figures.json').write_text(json.dumps(proof, indent=2)+'\n')

    def fraction(recipe, mode, group):
        row = lookup[recipe, mode, group]
        return f"{row['successes']}/{row['completed']}"

    text = ['# v9 扰动覆盖配对实验：实际完成结果', '',
            '两组各2000次动作更新，80条新增开发rollout；另复用80条v8同预算结果。',
            '单训练seed、已暴露的开发案例，不是完整LIBERO-Plus或新的未见测试。', '',
            '|增强配方|设置|Clean|OOD|光照|背景|传感器|', '|---|---|---:|---:|---:|---:|---:|']
    for recipe in RECIPES:
        for mode in MODES:
            text.append('|'+recipe+'|'+mode+'|'+'|'.join(fraction(recipe, mode, g) for g in GROUPS)+'|')
    text += ['', '## 传感器子类别：保留未覆盖项', '',
             '|类别|旧增强对照|旧增强一致性|新增强对照|新增强一致性|', '|---|---:|---:|---:|---:|']
    for family in sensor_audit['noise_mapping'].values():
        values = []
        for recipe in RECIPES:
            for mode in MODES:
                row = next(r for r in sensor_rows if (r['recipe'], r['mode'], r['family']) == (recipe, mode, family))
                values.append('unavailable (0 planned)' if not row['planned'] else f"{row['successes']}/{row['completed']}")
        text.append('|'+family+'|'+'|'.join(values)+'|')
    text += ['', '该开发清单每模型包含1个Gaussian、3个zoom、5个fog、1个glass案例；没有motion blur案例。',
             '这些极小子组仅用于描述，不能当作各扰动类别稳定成功率或五类完整评测。',
             '保留既定80条清单，不因训练增强包含motion blur而在查看成绩后追加或替换案例。']
    text += ['', '## 全部配对翻转：不只展示收益案例', '']
    for row in pairs:
        if row['comparison'] in ['gain', 'loss']:
            text.append(f"- 同新增强 method vs control：{row['case_id']}，{row['suite']}，{row['comparison']}。")
    text += ['', '相对旧增强的全部翻转：', '']
    for row in cross:
        if row['comparison'] in ['gain', 'loss']:
            text.append(f"- {row['mode']}：{row['case_id']}，{row['category']}，{row['comparison']}。")
    text += ['', '## 解释边界', '',
             '40/40组间及80/80跨配方的初始物理状态/输入通过核对；每次trial重置counter、缓存和RNG。执行后状态可自然分歧。',
             '同v9增强内比较额外memory一致性loss；v8→v9同时改变增强分布，不能把其收益全归因于alignment。',
             '官方Plus传感器类别启发了增强覆盖，但实际训练使用自定义近似，不是官方算子逐位复现。',
             'memory目标是自身stop-gradient clean student，不是新增冻结语义教师。没有在线教师。',
             '教师/辅助loss下降不是成功率证据；单seed小子集的净成功数不等于普遍显著性。没有伪造人类审阅或语义失败标注。',
             f'实际策略失败终止类型：{dict(failures)}。不为改善成绩重跑真实step-limit失败。', '',
             '## 成本与入口', '',
             f'v9实际分配GPU秒：{total if total is not None else "unavailable（评测会计查询失败，不能用申请上限代替）"}；旧v8费用另计25505秒。CPU分析不算GPU。',
             '全部视频：evaluation/control_gallery.html；逐例CSV：evaluation/closedloop_by_case.csv。',
             '同预算新旧配方逐例比较：evaluation/recipe_comparison_pairs.csv。',
             '图：figures/success_rate_matched2000.png、figures/success_rate_recipe_comparison2000.png。',
             '训练/验证：learning_progress.md；当前checkpoint、协议、源码哈希均在各evidence入口保留。', '',
             '下一步决定须在完整结果人工核对后记录；本脚本不自动选checkpoint、不启动续训/三seed/预留测试，也不宣布目标达成。']
    (TRAIN/'completed_findings.md').write_text('\n'.join(text)+'\n')
    print(json.dumps(dict(status=proof['status'], figure_files=len(files), total_v9_GPU_seconds=total)))


if __name__ == '__main__':
    main()
