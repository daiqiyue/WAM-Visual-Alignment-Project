"""Present the completed, locked development evaluation; never run a policy."""
import argparse
import csv
import datetime
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
ROOT = BASE.parents[1]
ARMS = ('none', 'current', 'future')
CATEGORIES = ('Clean', 'Light Conditions', 'Background Textures', 'Sensor Noise', 'OOD')
LABELS = dict(none='No alignment', current='Current alignment', future='Future alignment')


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def check_sources():
    plan = read(HERE / 'report_plan.json')
    assert plan['identity_sha256'] == identity({k: v for k, v in plan.items() if k != 'identity_sha256'})
    for filename, wanted in plan['sources'].items():
        assert sha(ROOT / filename) == wanted, filename
    evaluation = read(BASE / 'evaluation_plan.json')
    assert evaluation['identity_sha256'] == plan['scientific_evaluation_plan_sha256']
    assert all(evaluation['models'][a]['step'] == 7500 for a in ARMS)
    return plan, evaluation


def completed_inputs(evaluation):
    # Absence or incompleteness must prevent a final plot/report.
    done = read(BASE / 'evaluation_completed.json')
    assert done['status'] == 'completed' and done['new_valid_rollouts'] == 420
    source = Path(done['summary'])
    assert sha(source) == done['summary_sha256']
    summary = read(source)
    assert summary['status'] == 'completed' and summary['new_valid_rollouts'] == 420
    with source.with_name('rollouts.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == len({(r['arm'], r['case_id']) for r in rows}) == 420
    assert {(r['arm'], r['case_id']) for r in rows} == {(a, c['case_id']) for a in ARMS for c in evaluation['cases']}
    rates = {}
    for a in ARMS:
        assert summary['models'][a]['step'] == 7500
        assert summary['models'][a]['sha256'] == evaluation['models'][a]['sha256']
        for category in CATEGORIES:
            group = [r for r in rows if r['arm'] == a and
                     ((r['category'] != 'Clean') if category == 'OOD' else r['category'] == category)]
            assert len(group) == {'Clean': 20, 'OOD': 120}.get(category, 40)
            assert all(r['success'] in ('0', '1') and r['checkpoint_sha256'] == evaluation['models'][a]['sha256'] for r in group)
            original = next(r for r in summary['rates'] if r['arm'] == a and r['category'] == category)
            successes = sum(int(r['success']) for r in group)
            assert original['successes'] == successes and original['trials'] == len(group)
            rates[a, category] = (successes, len(group))
    paired_done = read(BASE / 'paired_analysis/completed.json')
    assert paired_done['status'] == 'completed'
    paired_path = Path(paired_done['results']) / 'paired_summary.json'
    assert sha(paired_path) == paired_done['report_sha256']
    paired = read(paired_path)
    assert paired['status'] == 'completed' and paired['source_summary_sha256'] == sha(source)
    assert paired['source_rollouts_sha256'] == sha(source.with_name('rollouts.csv'))
    assert paired_done['protocol_sha256'] == read(BASE / 'paired_analysis/protocol.json')['identity_sha256']
    assert len(paired['contrasts']) == 15
    costs = read(ROOT / 'alignment/v80_recovery_7159498/final_cost_audit.json')
    assert costs['status'] == 'completed_CPU_accounting' and costs['total_GPU_seconds'] is not None
    return source, summary, rows, rates, paired_path, paired, costs


def main(check=False):
    plan, evaluation = check_sources()
    if check and not (BASE / 'evaluation_completed.json').exists():
        try:
            completed_inputs(evaluation)
        except FileNotFoundError:
            print(json.dumps(dict(status='completed_CPU_incomplete_input_rejection_check',
                                  complete_evaluation=False, report_generated=False,
                                  new_training_updates=0, new_rollouts=0)))
            return
        raise AssertionError('Incomplete evaluation unexpectedly admitted')
    source, summary, rows, rates, paired_path, paired, costs = completed_inputs(evaluation)
    if check:
        print(json.dumps(dict(status='completed_CPU_full_input_check', report_generated=False)))
        return
    from v34 import safe_storage
    safe_storage.BASE = HERE
    capacity = safe_storage.storage_check(5_000_000)
    now = datetime.datetime.now(datetime.timezone.utc)
    out = source.parent / 'final_review' / now.strftime('%Y%m%dT%H%M%S%fZ')
    out.mkdir(parents=True, exist_ok=False)

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    fig, ax = plt.subplots(figsize=(10, 4.6))
    x = np.arange(len(CATEGORIES))
    for index, (a, color) in enumerate(zip(ARMS, ('#777777', '#4679BD', '#D88936'))):
        values = [100 * rates[a, c][0] / rates[a, c][1] for c in CATEGORIES]
        bars = ax.bar(x + (index - 1) * .25, values, width=.23, color=color, label=LABELS[a])
        ax.bar_label(bars, labels=[f'{v:.1f}%' for v in values], fontsize=9, padding=3)
    ax.set_xticks(x, ['Clean', 'Lighting', 'Background', 'Sensor', 'OOD overall'])
    ax.set_ylabel('Success rate (%)')
    ax.set_ylim(0, 115)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(frameon=False, loc='upper center', bbox_to_anchor=(.5, 1.17), ncol=3)
    fig.text(.5, .01, '1 seed | exposed LIBERO-Plus development subset | 7,500 updates', ha='center', fontsize=9)
    fig.tight_layout(rect=[0, .04, 1, .98])
    for extension in ('png', 'pdf'):
        fig.savefig(out / f'success_rates.{extension}', dpi=200, bbox_inches='tight')
    plt.close(fig)
    table = []
    for a in ARMS:
        for category in CATEGORIES:
            successes, trials = rates[a, category]
            table.append(dict(arm=a, category=category, successes=successes, trials=trials,
                              success_rate_percent=100 * successes / trials))
    with (out / 'success_rates.csv').open('x') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)

    lines = ['# 原生接口视觉对齐：完整开发评测', '', f'完成时间 UTC {now.isoformat()}。420条全部核验；本汇总新增训练和rollout均为0。', '',
             '## 比较的是什么', '',
             '三个分支独立从共同C0开始，仅用308个clean LIBERO-10训练episodes，71个episodes用于独立验证。评测固定7500更新权重，训练覆盖7206个独特窗口。已经保存的10000端点不替换本轮评测权重。发布C0见过libero_all。', '',
             '保留H17全部784个当前/future-noise位置，通过8层零初始化残差reader供原动作DiT读取。原动作主体冻结，训练action/video LoRA及reader，并非从头训练完整action head。none不加视觉对齐；current使用V-JEPA2当前目标；future使用近未来目标。冻结教师和共同固定readout仅用于loss，推理删除。共同readout预拟合使用过clean当前及未来标签，current不称完全future-free先验。', '',
             '## 原始成功数', '', '| 场景 | No alignment | Current alignment | Future alignment |', '|---|---:|---:|---:|']
    for category in CATEGORIES:
        cells = []
        for a in ARMS:
            successes, trials = rates[a, category]
            cells.append(f'{100 * successes / trials:.1f}%（{successes}/{trials}）')
        lines.append('| ' + category + ' | ' + ' | '.join(cells) + ' |')
    lines += ['', '![Success rates](success_rates.png)', '', '## 同案例配对得失', '',
              '| 对比 | 类别 | 新增成功 / 新增失败 | 净差（百分点） | 任务bootstrap描述区间 |', '|---|---|---:|---:|---:|']
    for contrast in paired['contrasts']:
        ci = contrast['descriptive_task_cluster_bootstrap95']
        lines.append(f'| {contrast["treatment"]} − {contrast["control"]} | {contrast["category"]} | '
                     f'{len(contrast["wins"])} / {len(contrast["losses"])} | {contrast["delta_percentage_points"]:+.2f} | '
                     f'[{ci["low"]:+.2f}, {ci["high"]:+.2f}] |')
    lines += ['', '区间复用事先锁定的10任务cluster bootstrap，不代表跨训练seed或未见扰动的不确定性。全部正、负和不变案例及双方录像路径保留在原paired_analysis/case_pairs.csv，不能只展示改善案例。', '',
              '## 与目标的距离', '']
    for a in ARMS:
        clean = 100 * rates[a, 'Clean'][0] / rates[a, 'Clean'][1]
        ood = 100 * rates[a, 'OOD'][0] / rates[a, 'OOD'][1]
        lines.append(f'- {LABELS[a]}：clean {clean:.1f}%，OOD {ood:.1f}%，相差{clean-ood:.1f}个百分点。')
    contrasts = [c for c in paired['contrasts'] if c['treatment'] == 'future' and c['category'] == 'OOD']
    assert {c['control'] for c in contrasts} == {'none', 'current'}
    lines += ['', '## 下一步决定', '']
    if all(c['delta_percentage_points'] > 0 and c['descriptive_task_cluster_bootstrap95']['low'] > 0 for c in contrasts):
        lines += ['这个已暴露开发子集观察到future相对两个对照的正向配对信号；尚不足以认定普遍鲁棒性或完成项目目标。下一步应先审查证据并锁定后续验证协议，训练仍暂停，不自动扩步数或三seed。']
    else:
        lines += ['本次完整开发比较尚不足以确认未来目标带来可信的额外OOD净收益。保留全部正负结果，训练仍暂停。需要先解释监督到动作可用表示的转换，以及实际action head适配范围；本轮不自动增加训练步数或重训新head。']
    lines += ['', '## 成本与范围', '',
              f'- 本轮部署、420条计分评测、失败基础设施尝试和零动作探针合计GPU分配时间：{costs["total_GPU_seconds"]/3600:.3f}小时，含加载、文件系统容量检查等待等，不是纯推理耗时。',
              f'- 其中已完成基础设施失败和独立零动作探针：{costs["completed_infrastructure_and_probe_GPU_seconds"]} GPU秒。原失败及源码快照均保留。',
              '- 主训练的已保存10000更新总成本与本轮7500评测分开记录，不能把整个项目费用当作单个蒸馏成本。',
              '- 一个训练seed，10个任务，各2个clean初始化；每类OOD各4例/任务。仅覆盖Long/LIBERO-10对应的三类已暴露开发扰动，不是完整LIBERO-Plus或未见final。',
              '- 恢复只针对首次策略动作前中断的基础设施任务；原始精确guard未放宽，真实step-limit失败保留，不为改善成绩重跑。',
              '- 旧32-token同权重恢复原生输入的clean5/20→20/20是接口兼容性证据，不能归因于视觉对齐。', '',
              '## 原始证据', '', f'- Primary summary: {source}', f'- Paired summary: {paired_path}',
              f'- Case pairs / videos: {paired_path.parent / "case_pairs.csv"}',
              f'- Cost audit: {ROOT / "alignment/v80_recovery_7159498/final_cost_audit.json"}', '']
    (out / 'findings.md').write_text('\n'.join(lines))
    provenance = dict(status='completed', utc=now.isoformat(), results=str(out),
                      report_plan_sha256=plan['identity_sha256'], source_summary_sha256=sha(source),
                      paired_summary_sha256=sha(paired_path), report_sha256=sha(out / 'findings.md'),
                      figure_sha256=sha(out / 'success_rates.png'), capacity=capacity,
                      new_training_updates=0, new_rollouts=0, project_goal_achieved=False)
    (out / 'provenance.json').write_text(json.dumps(provenance, indent=2) + '\n')
    (HERE / 'completed.json').write_text(json.dumps(provenance, indent=2) + '\n')
    print(json.dumps(provenance))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--check', action='store_true')
    main(parser.parse_args().check)
