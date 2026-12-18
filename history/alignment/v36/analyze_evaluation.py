"""Summarize only fully verified matched 5k development outcomes."""
import csv
import json
import os
import subprocess
from pathlib import Path

import numpy as np
os.environ.setdefault('MPLCONFIGDIR', '/tmp/researcher_v36_eval_matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from v33.common import now, sha, write
from v34 import safe_storage
from .evaluate import ARMS, ASSETS, BASE, folder_key, load_plan, validate_result


def save_csv(path, rows):
    with path.open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    assert not (BASE / 'evaluation_completion.json').exists(), 'Preserve completed result evidence'
    plan = load_plan()
    jobs = json.loads((BASE / 'evaluation_jobs.json').read_text())
    assert len(jobs) == 16
    ids = {str(value) for value in jobs.values()}
    actual = subprocess.check_output(['sacct', '-j', ','.join(sorted(ids)), '-n', '-P',
        '--format=JobIDRaw,State,ExitCode,ElapsedRaw'], text=True, timeout=60)
    scheduler = {p[0]: dict(state=p[1], exit_code=p[2], seconds=int(p[3]))
                 for line in actual.splitlines() if (p := line.split('|'))[0] in ids}
    assert set(scheduler) == ids
    assert all(v['state'] == 'COMPLETED' and v['exit_code'] == '0:0' for v in scheduler.values())
    safe_storage.BASE = BASE
    safe_storage.storage_check(10_000_000)
    output = ASSETS / 'results'
    output.mkdir(parents=True, exist_ok=True)
    alias = BASE / 'results'
    if not alias.exists():
        alias.symlink_to(output, target_is_directory=True)
    rows, evidence, timings = [], {}, {}
    for arm in ARMS:
        by_case = {}
        latencies, peaks = [], []
        for shard in range(4):
            path = BASE / 'evaluation' / folder_key(arm) / f'shard{shard}/status.json'
            status = json.loads(path.read_text())
            assert status['status'] == 'completed' and status['completed_trials'] == 10
            assert status['plan_sha256'] == plan['identity_sha256']
            assert str(status['job_id']) == str(jobs[f'{arm}_shard{shard}'])
            assert status['checkpoint_sha256'] == plan['models'][arm]['sha256']
            assert status['inference_contract']['alignment_projector_retained'] == (arm == 'distilled_current')
            assert status['inference_contract']['online_encoder_retained'] == (arm == 'online_current')
            evidence[str(path)] = sha(path)
            peaks.append(status['peak_torch_allocated_bytes'])
            for result in status['results']:
                assert result['case_id'] not in by_case
                by_case[result['case_id']] = result
        assert set(by_case) == {c['case_id'] for c in plan['cases']}
        for case in plan['cases']:
            path = Path(by_case[case['case_id']]['metadata'])
            result = json.loads(path.read_text())
            model = dict(arm=arm, **plan['models'][arm])
            validate_result(path.parent, result, case, model, plan)
            assert result['v36_completed'] and result['checkpoint_sha256'] == model['sha256']
            assert result['category'] == case['category']
            evidence[str(path)] = sha(path)
            rows.append(dict(arm=arm, case_id=case['case_id'], task_index=case['task_index'],
                category=case['category'], success=int(result['success']), steps=result['steps'],
                checkpoint_sha256=model['sha256'], job=result['job_id'], metadata=str(path)))
            timing = path.parent / 'policy_timing.json'
            if timing.exists():
                data = json.loads(timing.read_text())
                assert len(data['seconds']) == (result['steps'] + 7) // 8
                latencies.extend(data['seconds'])
                evidence[str(timing)] = sha(timing)
        timings[arm] = dict(median_chunk_seconds=float(np.median(latencies)) if latencies else None,
            p95_chunk_seconds=float(np.percentile(latencies, 95)) if latencies else None,
            measured_chunks=len(latencies), peak_allocated_bytes=max(peaks),
            online_encoder_included=arm == 'online_current',
            scope='complete resident policy; excludes rendering/IPC; missing timings never imputed')
    assert len(rows) == 160
    save_csv(output / 'rollouts.csv', rows)
    rates = []
    categories = ['Clean', 'Light Conditions', 'Background Textures', 'Sensor Noise']
    for arm in ARMS:
        for category in [*categories, 'OOD']:
            subset = [r for r in rows if r['arm'] == arm and
                      (r['category'] != 'Clean' if category == 'OOD' else r['category'] == category)]
            assert len(subset) == (30 if category == 'OOD' else 10)
            success = sum(r['success'] for r in subset)
            rates.append(dict(arm=arm, category=category, successes=success, trials=len(subset),
                              success_percent=100 * success / len(subset)))
    save_csv(output / 'success_rates.csv', rates)
    pairs = []
    keyed = {(r['arm'], r['case_id']): r for r in rows}
    for candidate in ['online_current', 'distilled_current']:
        for control in ['baseline5000', 'patch5000']:
            for category in [*categories, 'OOD']:
                cases = [c for c in plan['cases'] if
                         (c['category'] != 'Clean' if category == 'OOD' else c['category'] == category)]
                wins = sum(keyed[candidate, c['case_id']]['success'] > keyed[control, c['case_id']]['success'] for c in cases)
                losses = sum(keyed[candidate, c['case_id']]['success'] < keyed[control, c['case_id']]['success'] for c in cases)
                pairs.append(dict(candidate=candidate, control=control, category=category,
                    trials=len(cases), wins=wins, losses=losses, ties=len(cases) - wins - losses,
                    net_successes=wins - losses, difference_pp=100 * (wins - losses) / len(cases)))
    save_csv(output / 'paired_comparisons.csv', pairs)
    figure, axes = plt.subplots(1, 2, figsize=(8, 3.6), layout='constrained')
    colors = ['#64748b', '#a78bfa', '#ea580c', '#0891b2']
    labels = ['No alignment', 'Patch control', 'Online Theia', 'Distilled input']
    for axis, category in zip(axes, ['Clean', 'OOD']):
        values = [next(r for r in rates if r['arm'] == arm and r['category'] == category) for arm in ARMS]
        axis.bar(range(4), [r['success_percent'] for r in values], color=colors, width=.65)
        for x, row in enumerate(values):
            axis.text(x, row['success_percent'] + 2, f'{row["successes"]}/{row["trials"]}', ha='center', fontsize=9)
        axis.set(ylim=(0, 110), title=category, ylabel='Success (%)', xticks=range(4))
        axis.set_xticklabels(labels, rotation=20, ha='right', fontsize=8)
        axis.spines[['top', 'right']].set_visible(False)
    figure.suptitle('Matched 5k checkpoints · one seed · exposed development subset', fontsize=10)
    for suffix in ['png', 'pdf']:
        figure.savefig(output / ('success_rates.' + suffix), dpi=170)
    plt.close(figure)
    report = dict(status='completed', utc=now(), unique_valid_rollouts=160, models=4,
        plan_sha256=plan['identity_sha256'], scheduler=scheduler,
        allocated_evaluation_GPU_hours=sum(v['seconds'] for v in scheduler.values()) / 3600,
        rates=rates, pairs=pairs, timing=timings, evidence_sha256=evidence,
        protocol='one seed, 10 tasks, one initialization per task/category; exposed development, not full LIBERO-Plus',
        inference_cost_difference='online Theia retained only in online arm; student projector retained only in distilled arm',
        no_unseen_generalization_claim=True, no_automatic_training_extension=True)
    write(output / 'summary.json', report)
    write(BASE / 'evaluation_completion.json', dict(status='completed', utc=now(),
        unique_valid_rollouts=160, summary=str(output / 'summary.json'), summary_sha256=sha(output / 'summary.json')))
    text = ['# 当前语义读取的闭环开发结果', '',
        '四个模型均为独立C0谱系的5000步端点。仅使用clean LIBERO-10训练；评测为已暴露的LIBERO-10/Long视觉开发子集，不是完整或未见LIBERO-Plus。', '',
        '| 方法 | Clean | 光照 | 背景 | 传感器 | OOD |', '|---|---|---|---|---|---|']
    for arm, label in zip(ARMS, labels):
        values = [next(r for r in rates if r['arm'] == arm and r['category'] == c) for c in [*categories, 'OOD']]
        text.append('| ' + label + ' | ' + ' | '.join(f'{r["success_percent"]:.1f}% ({r["successes"]}/{r["trials"]})' for r in values) + ' |')
    text += ['', '这是每任务每类别一个起点、一个训练seed的探索性比较。原始成功数和逐案例配对优先，不据此宣称普遍显著性。在线Theia和蒸馏输入的教师/计算差异是系统差异，不能解释成单一loss的因果效果。', '',
        '[逐案例](results/rollouts.csv) · [配对](results/paired_comparisons.csv) · [成功率图](results/success_rates.png) · [成本和证据](results/summary.json)', '']
    (BASE / 'evaluation_findings.md').write_text('\n'.join(text))
    print(json.dumps(dict(status='completed', valid_rollouts=160, rates=rates)), flush=True)


if __name__ == '__main__':
    main()
