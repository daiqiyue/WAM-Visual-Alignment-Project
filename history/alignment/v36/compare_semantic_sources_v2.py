"""Execute the predeclared direct source comparison on all completed trials."""
import csv
import json
from pathlib import Path

from v33.common import ROOT, digest, now, sha, write

BASE = ROOT / 'alignment/v36'
GROUPS = ['Clean', 'Light Conditions', 'Background Textures', 'Sensor Noise', 'OOD']


def paired(rows, cases, candidate='online_current', control='distilled_current'):
    keyed = {(row['arm'], row['case_id']): row for row in rows}
    assert len(keyed) == len(rows), 'Duplicate policy/case'
    output = []
    for group in GROUPS:
        selected = [case for case in cases if
            (case['category'] != 'Clean' if group == 'OOD' else case['category'] == group)]
        successes = [sum(int(keyed[arm, case['case_id']]['success']) for case in selected)
                     for arm in [candidate, control]]
        wins, losses = [], []
        for case in selected:
            first = int(keyed[candidate, case['case_id']]['success'])
            second = int(keyed[control, case['case_id']]['success'])
            if first > second:
                wins.append(case['case_id'])
            elif first < second:
                losses.append(case['case_id'])
        output.append(dict(candidate=candidate, control=control, category=group,
            candidate_successes=successes[0], control_successes=successes[1], trials=len(selected),
            wins=len(wins), losses=len(losses), ties=len(selected) - len(wins) - len(losses),
            net_successes=len(wins) - len(losses),
            difference_pp=100 * (len(wins) - len(losses)) / len(selected),
            win_case_ids=wins, loss_case_ids=losses))
    return output


def main():
    from v34 import safe_storage
    safe_storage.BASE = BASE
    safe_storage.storage_check(1_000_000)
    completion = json.loads((BASE / 'evaluation_completion.json').read_text())
    assert completion['status'] == 'completed' and completion['unique_valid_rollouts'] == 160
    summary_path = Path(completion['summary'])
    assert sha(summary_path) == completion['summary_sha256']
    summary = json.loads(summary_path.read_text())
    plan = json.loads((BASE / 'evaluation_plan.json').read_text())
    source_plan = json.loads((BASE / 'source_comparison_plan.json').read_text())
    assert summary['plan_sha256'] == plan['identity_sha256']
    cases = json.loads((BASE / 'closedloop_pilot_cases.json').read_text())
    assert source_plan['case_list_sha256'] == cases['case_list_sha256'] == digest(cases['cases'])
    assert cases['cases'] == plan['cases']
    assert sorted(source_plan['cases']) == sorted(case['case_id'] for case in plan['cases'])
    rows = list(csv.DictReader((summary_path.parent / 'rollouts.csv').open()))
    assert len(rows) == 160
    for row in rows:
        path = Path(row['metadata'])
        assert sha(path) == summary['evidence_sha256'][str(path)]
        actual = json.loads(path.read_text())
        assert actual['v36_completed'] and int(actual['success']) == int(row['success'])
        assert actual['checkpoint_sha256'] == plan['models'][row['arm']]['sha256']
        assert actual['category'] == row['category'] and actual['case_id'] == row['case_id']
    comparisons = paired(rows, plan['cases'])
    result = dict(status='completed', utc=now(), comparisons=comparisons,
        plan_sha256=sha(BASE / 'source_comparison_plan.json'),
        evaluation_summary_sha256=sha(summary_path), script_sha256=sha(__file__),
        timing={arm: summary['timing'][arm] for arm in ['online_current', 'distilled_current']},
        interpretation=source_plan['interpretation'], new_rollouts=0,
        no_single_loss_causal_claim=True, no_unseen_generalization_claim=True)
    output = summary_path.parent / 'semantic_source_comparison.json'
    assert not output.exists(), 'Preserve completed analysis'
    write(output, result)
    with (output.with_suffix('.csv')).open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(comparisons[0]))
        writer.writeheader()
        for row in comparisons:
            writer.writerow({key: json.dumps(value) if isinstance(value, list) else value for key, value in row.items()})
    lines = ['# 在线教师与蒸馏当前特征：直接配对比较', '',
        '预先固定40案例、同为5000步、一个训练seed。复用已完成的160条评测，新增rollout为0。', '',
        '| 类别 | 在线Theia | 蒸馏输入 | 在线获益 | 在线损失 | 净差 |',
        '|---|---|---|---|---|---|']
    for row in comparisons:
        lines.append(f"| {row['category']} | {row['candidate_successes']}/{row['trials']} | "
            f"{row['control_successes']}/{row['trials']} | {row['wins']} | {row['losses']} | {row['difference_pp']:+.1f}pp |")
    lines += ['', '逐案例获益和损失均保存在JSON/CSV，不只展示正向案例。', '',
        '在线Theia保留当前RGB编码器，蒸馏输入保留小projector。比较包含特征来源和在线计算差异，不能归因于单一loss；动作发生变化或对齐loss下降不等于控制收益。', '',
        '每个任务/类别只有一个初始化；这是已暴露的LIBERO-10/Long视觉开发子集，不是完整LIBERO-Plus，不支持普遍显著性结论。', '',
        '[逐案例配对与成本](results/semantic_source_comparison.json) · [CSV](results/semantic_source_comparison.csv)', '']
    (BASE / 'semantic_source_comparison.md').write_text('\n'.join(lines))
    print(json.dumps(dict(status='completed', comparisons=comparisons)), flush=True)


if __name__ == '__main__':
    main()
