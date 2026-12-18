"""Verify the complete fixed-endpoint baseline without scoring partial methods."""
import csv
import json
import subprocess

import numpy as np

from .common import ASSETS, BASE, load_plan, now, sha, write

CATEGORIES = ['Clean', 'Light Conditions', 'Background Textures', 'Sensor Noise']


def main():
    plan = load_plan('training_plan.json')
    model = json.loads((BASE / 'evaluation_models.json').read_text())['models']['baseline']
    assert model['step'] == 20000 and sha(model['checkpoint']) == model['sha256']
    statuses = [json.loads((BASE / 'evaluation/baseline' / f'shard{i}/status.json').read_text()) for i in range(7)]
    assert all(s['status'] == 'completed' and s['completed_trials'] == 20 for s in statuses)
    jobs = {str(s['job_id']) for s in statuses}
    result = subprocess.run(['sacct', '-j', ','.join(sorted(jobs)), '-n', '-P',
        '--format=JobIDRaw,State,ExitCode,ElapsedRaw,NodeList'], text=True, capture_output=True,
        check=True, timeout=60)
    accounting = {line.split('|')[0]: line.split('|')[1:]
                  for line in result.stdout.splitlines() if line.split('|')[0] in jobs}
    assert set(accounting) == jobs
    assert all(values[:2] == ['COMPLETED', '0:0'] for values in accounting.values())
    rows, sources, chunks = [], {}, 0
    for case in plan['evaluation']['cases']:
        trial = ASSETS / 'rollouts/baseline' / case['suite'] / case['case_id']
        metadata_path = trial / 'metadata.json'
        value = json.loads(metadata_path.read_text())
        assert value['v34_completed'] and value['status'] == 'completed'
        assert value['checkpoint_sha256'] == model['sha256']
        assert value['protocol_sha256'] == plan['identity_sha256']
        assert value['reset_and_all_chunk_seeds_verified']
        expected = json.loads((ASSETS / 'canonical_starts' / (case['case_id'] + '.json')).read_text())
        guard = json.loads((trial / 'canonical_start_guard.json').read_text())
        assert guard['passed'] and guard['actual'] == expected
        assert json.loads((trial / 'raw_initial_state_guard.json').read_text())['passed']
        reset = json.loads((trial / 'reset.json').read_text())
        assert reset['counter'] == reset['reference_cache_entries_after'] == 0
        trace = [json.loads(line) for line in (trial / 'action_trace.jsonl').read_text().splitlines()]
        assert len(trace) == (value['steps'] + 7) // 8
        assert all(r['chunk'] == i and r['counter_before'] == i and r['video_seed'] == 7 + i
                   and r['action_seed'] == 8 + i for i, r in enumerate(trace))
        actions = np.load(trial / 'actions.npy', allow_pickle=False)
        assert actions.shape == (value['steps'], 7) and np.isfinite(actions).all()
        assert list(trial.glob('*.mp4'))
        chunks += len(trace)
        sources[str(metadata_path)] = sha(metadata_path)
        rows.append(dict(case_id=case['case_id'], task_index=case['task_index'], category=case['category'],
            suite=case['suite'], success=int(value['success']), steps=value['steps'],
            termination_reason=value['termination_reason'], metadata=str(metadata_path)))
    assert len(rows) == len({r['case_id'] for r in rows}) == 140
    totals = []
    for category in CATEGORIES + ['OOD']:
        cases = [r for r in rows if r['category'] == category or category == 'OOD' and r['suite'] != 'clean']
        assert len(cases) == (20 if category == 'Clean' else 120 if category == 'OOD' else 40)
        success = sum(r['success'] for r in cases)
        totals.append(dict(category=category, successes=success, trials=len(cases), percent=100 * success / len(cases)))
    for name, items in [('baseline_20000_rollouts', rows), ('baseline_20000_rates', totals)]:
        with (BASE / (name + '.csv')).open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(items[0]))
            writer.writeheader()
            writer.writerows(items)
    latencies = [v for s in statuses for v in s['chunk_latency_seconds']]
    summary = dict(status='completed', utc=now(), arm='baseline', step=20000, valid_rollouts=140,
        model=model, protocol_sha256=plan['identity_sha256'], totals=totals,
        scheduler=accounting, source_metadata_sha256=sources, script_sha256=sha(__file__),
        chunk_latency_median_seconds=float(np.median(latencies)), action_chunks=chunks,
        latency_samples=len(latencies), timing_covers_all_chunks=len(latencies) == chunks,
        additional_optimizer_updates=0, additional_rollouts=0,
        scope='one seed; exposed LIBERO-10/Long visual development subset, not full LIBERO-Plus',
        candidate_comparison='pending complete matched evaluation; baseline results do not change configurations')
    write(BASE / 'baseline_20000_completed.json', summary)
    document = ['# 20,000 步无对齐基线：完整闭环结果', '',
        f'核验时间：{summary["utc"]}。七个评测作业均实际 COMPLETED、退出码 0:0；140 个案例逐项核验通过。', '',
        '| 条件 | 成功数 | 成功率 |', '|---|---|---|']
    for row in totals:
        document.append(f'| {row["category"]} | {row["successes"]}/{row["trials"]} | {row["percent"]:.1f}% |')
    document += ['', '该结果来自预先固定的 20,000 步无对齐继续训练端点，后训练只用 clean LIBERO-10，发布 C0 见过 libero_all。它是一个 seed、已暴露的 LIBERO-10/Long 对应视觉开发子集；不能称为完整 LIBERO-Plus 或未见测试。', '',
        '保留所有真实策略失败；当前没有根据本结果修改其他分支的配置或 checkpoint。其余方法的完整配对比较仍待完成，不能用部分案例给出最终收益结论。', '',
        '[逐案例结果](baseline_20000_rollouts.csv) · [分项成功率](baseline_20000_rates.csv) · [终态与来源](baseline_20000_completed.json)', '']
    (BASE / 'baseline_20000_completed.md').write_text('\n'.join(document))
    print(json.dumps(dict(status='completed', totals=totals)), flush=True)


if __name__ == '__main__':
    main()
