"""Summarize all40 locked new outcomes and40 read-only20k references."""
import csv
import json
import os
from pathlib import Path
import subprocess

import numpy as np
os.environ.setdefault('MPLCONFIGDIR', '/tmp/researcher_v37_matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from v33.common import now, sha, write
from v34 import safe_storage
from .evaluate import BASE, ASSETS, load_plan, validate_result

GROUPS = ['Clean', 'Light Conditions', 'Background Textures', 'Sensor Noise', 'OOD']


def save_csv(path, rows):
    with path.open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    assert not (BASE / 'evaluation_completion.json').exists()
    plan = load_plan()
    jobs = json.loads((BASE / 'evaluation_jobs.json').read_text())
    assert len(jobs) == 4
    ids = {str(job) for job in jobs.values()}
    raw = subprocess.check_output(['sacct', '-j', ','.join(sorted(ids)), '-n', '-P',
        '--format=JobIDRaw,State,ExitCode,ElapsedRaw'], text=True, timeout=45)
    states = {parts[0]: dict(state=parts[1], exit_code=parts[2], seconds=int(parts[3]))
        for line in raw.splitlines() if (parts := line.split('|'))[0] in ids}
    assert set(states) == ids and all(s['state'] == 'COMPLETED' and s['exit_code'] == '0:0' for s in states.values())
    rows, evidence, latencies, peaks = [], {}, [], []
    cases = {case['case_id']: case for case in plan['cases']}
    model = dict(arm='scratch_baseline', **plan['models']['scratch_baseline'])
    seen = set()
    for shard in range(4):
        path = BASE / 'evaluation/scratch_baseline' / f'shard{shard}/status.json'
        status = json.loads(path.read_text())
        assert status['status'] == 'completed' and status['completed_trials'] == 10
        assert status['plan_sha256'] == plan['identity_sha256']
        assert str(status['job_id']) == str(jobs[f'scratch_baseline_shard{shard}'])
        assert status['checkpoint_sha256'] == model['sha256']
        evidence[str(path)] = sha(path)
        peaks.append(status['peak_torch_allocated_bytes'])
        for record in status['results']:
            case_id = record['case_id']
            assert case_id not in seen
            seen.add(case_id)
            metadata = Path(record['metadata'])
            actual = json.loads(metadata.read_text())
            case = cases[case_id]
            validate_result(metadata.parent, actual, case, model, plan)
            assert actual['v37_completed'] and actual['checkpoint_sha256'] == model['sha256']
            video = metadata.parent / 'simulator_rollout.mp4'
            assert video.is_file() and video.stat().st_size > 0
            rows.append(dict(arm='scratch_baseline', case_id=case_id, task_index=case['task_index'],
                category=case['category'], success=int(actual['success']), steps=actual['steps'],
                metadata=str(metadata), video=str(video), checkpoint_sha256=model['sha256'], source='new v37 development'))
            evidence[str(metadata)] = sha(metadata)
            timing = metadata.parent / 'policy_timing.json'
            if timing.exists():
                measured = json.loads(timing.read_text())
                assert len(measured['seconds']) == (actual['steps'] + 7) // 8
                latencies.extend(measured['seconds'])
                evidence[str(timing)] = sha(timing)
    assert seen == set(cases) and len(rows) == 40
    for case in plan['cases']:
        reference = plan['reference'][case['case_id']]
        metadata = Path(reference['metadata'])
        assert sha(metadata) == reference['metadata_sha256']
        actual = json.loads(metadata.read_text())
        assert actual['v34_completed'] and actual['status'] == 'completed'
        assert actual['checkpoint_sha256'] == reference['checkpoint_sha256']
        assert actual['success'] == reference['success'] and actual['steps'] == reference['steps']
        rows.append(dict(arm='warm_reference', case_id=case['case_id'], task_index=case['task_index'],
            category=case['category'], success=int(actual['success']), steps=actual['steps'], metadata=str(metadata),
            video=str(metadata.parent / 'simulator_rollout.mp4'), checkpoint_sha256=reference['checkpoint_sha256'],
            source='reused v34 exposed development20k reference; different action initialization/architecture'))
        evidence[str(metadata)] = reference['metadata_sha256']
    rates, pairs = [], []
    keyed = {(row['arm'], row['case_id']): row for row in rows}
    for group in GROUPS:
        selected = [case for case in plan['cases'] if (case['category'] != 'Clean' if group == 'OOD' else case['category'] == group)]
        for arm in ['scratch_baseline', 'warm_reference']:
            successes = sum(keyed[arm, case['case_id']]['success'] for case in selected)
            rates.append(dict(arm=arm, category=group, successes=successes, trials=len(selected),
                success_percent=100 * successes / len(selected)))
        wins = [case['case_id'] for case in selected if keyed['scratch_baseline', case['case_id']]['success'] > keyed['warm_reference', case['case_id']]['success']]
        losses = [case['case_id'] for case in selected if keyed['scratch_baseline', case['case_id']]['success'] < keyed['warm_reference', case['case_id']]['success']]
        pairs.append(dict(category=group, wins=len(wins), losses=len(losses), ties=len(selected) - len(wins) - len(losses),
            net_successes=len(wins) - len(losses), trials=len(selected), win_case_ids=wins, loss_case_ids=losses))
    safe_storage.BASE = BASE
    safe_storage.storage_check(10_000_000)
    output = ASSETS / 'results'
    output.mkdir(parents=True, exist_ok=False)
    (BASE / 'results').symlink_to(output, target_is_directory=True)
    save_csv(output / 'rollouts.csv', rows)
    save_csv(output / 'success_rates.csv', rates)
    write(output / 'paired_cases.json', pairs)
    figure, axes = plt.subplots(1, 2, figsize=(6.5, 3.5), layout='constrained')
    for axis, group in zip(axes, ['Clean', 'OOD']):
        selected = [next(row for row in rates if row['arm'] == arm and row['category'] == group)
            for arm in ['warm_reference', 'scratch_baseline']]
        axis.bar([0, 1], [row['success_percent'] for row in selected], color=['#64748b', '#2563eb'], width=.6)
        for index, row in enumerate(selected):
            axis.text(index, row['success_percent'] + 2, f"{row['successes']}/{row['trials']}", ha='center')
        axis.set(ylim=(0, 110), title=group, ylabel='Success (%)', xticks=[0, 1],
            xticklabels=['Warm reference', 'Scratch baseline'])
        axis.tick_params(axis='x', labelrotation=12)
        axis.spines[['top', 'right']].set_visible(False)
    figure.suptitle('20k · different action initialization/architecture · exposed development', fontsize=9)
    for suffix in ['png', 'pdf']:
        figure.savefig(output / ('success_rates.' + suffix), dpi=160)
    plt.close(figure)
    result = dict(status='completed', utc=now(), new_valid_rollouts=40, reused_reference_rollouts=40,
        total_table_rows=80, plan_sha256=plan['identity_sha256'], rates=rates, pairs=pairs,
        allocated_new_evaluation_GPU_hours=sum(state['seconds'] for state in states.values()) / 3600,
        scheduler=states, evidence_sha256=evidence,
        policy_latency=dict(median_chunk_seconds=float(np.median(latencies)) if latencies else None,
            p95_chunk_seconds=float(np.percentile(latencies, 95)) if latencies else None,
            measured_chunks=len(latencies), peak_torch_allocated_bytes=max(peaks), scope='resident full policy; excludes rendering/IPC'),
        interpretation=plan['interpretation'],
        old5000_clean='0/4 old init0 cases; different cases, historical context only, no paired duration estimate',
        no_alignment_gain_claim=True, no_full_or_unseen_benchmark_claim=True,
        no_automatic_alignment_arm_or_further_training_expansion=True)
    write(output / 'summary.json', result)
    write(BASE / 'evaluation_completion.json', dict(status='completed', utc=now(), new_valid_rollouts=40,
        reused_reference_rollouts=40, summary=str(output / 'summary.json'), summary_sha256=sha(output / 'summary.json')))
    text = ['# 20k随机动作头的闭环训练充分性检查', '',
        '40条新开发rollout全部完成，复用40条旧20k参考策略结果，无旧结果重跑。两者的动作初始化、桥接架构和参数更新范围不同；这不是alignment的因果对比。', '',
        '| 模型 | Clean | 光照 | 背景 | 传感器 | OOD |', '|---|---|---|---|---|---|']
    for arm in ['warm_reference', 'scratch_baseline']:
        values = [next(row for row in rates if row['arm'] == arm and row['category'] == category) for category in GROUPS]
        text.append('| ' + arm + ' | ' + ' | '.join(f"{row['success_percent']:.1f}% ({row['successes']}/{row['trials']})" for row in values) + ' |')
    text += ['', '一个训练seed、每任务/类别一个初始化，已暴露的LIBERO-10/Long视觉开发子集，不是完整/未见LIBERO-Plus。旧5000步0/4为不同init0案例，仅作历史背景，不声称同案例控制提高。', '',
        '没有根据新成绩选checkpoint或删除案例；真实策略失败均保留。训练只使用clean LIBERO-10，C0视频见过libero_all。后续是否扩展教师分支须根据真实验证和控制证据另行决定。', '',
        '[全部逐案例与录像](results/rollouts.csv) · [配对获益和退化](results/paired_cases.json) · [学习曲线](learning_progress.md) · [成本和证据](results/summary.json)', '']
    (BASE / 'evaluation_findings.md').write_text('\n'.join(text))
    print(json.dumps(dict(status='completed', new_valid_rollouts=40, rates=rates)), flush=True)


if __name__ == '__main__':
    main()
