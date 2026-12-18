"""Verify 140 candidate rollouts and compare against three existing 20k controls."""
import json
import os
from pathlib import Path
import subprocess
import numpy as np

os.environ.setdefault('MPLCONFIGDIR', '/tmp/researcher_v35_matplotlib')

from v33.common import ROOT, SHARED, now, sha, write
from v33.analyze import CATEGORIES, csv_file
from v34.analyze_evaluation import paired_comparison
from v34 import safe_storage
from .advance import job_entries

BASE = ROOT / 'alignment/v35'
MAIN = ROOT / 'alignment/v34'
ASSETS = SHARED / 'assets/cosmos_visual_alignment/v35_action_prioritized_alignment'
CONTROL_ASSETS = SHARED / 'assets/cosmos_visual_alignment/v34_action_sensitive_alignment'


def main():
    assert not (BASE / 'completion.json').exists()
    plan = json.loads((BASE / 'training_plan.json').read_text())
    reference_plan = json.loads((MAIN / 'training_plan.json').read_text())
    assert plan['evaluation']['cases'] == reference_plan['evaluation']['cases']
    own_models = json.loads((BASE / 'evaluation_models.json').read_text())['models']
    control_models = json.loads((MAIN / 'evaluation_models.json').read_text())['models']
    models = dict(projected=own_models['projected'],
                  **{key: control_models[key] for key in ['baseline', 'patch', 'cross_view']})
    rows, scheduler_ids, inference = [], [], {}
    evidence = {str(BASE / 'training_plan.json'): sha(BASE / 'training_plan.json'),
                str(Path(__file__)): sha(__file__)}
    for arm, model in models.items():
        own = arm == 'projected'
        home, assets, protocol = (BASE, ASSETS, plan) if own else (MAIN, CONTROL_ASSETS, reference_plan)
        proof_path = home / ('verification/20000_completed.json' if own else f'verification/{arm}_completed.json')
        proof = json.loads(proof_path.read_text())
        assert proof['status'] == 'completed'
        checkpoint_sha = proof['checkpoint_sha256'] if own else proof['checkpoint']['sha256']
        assert model['step'] == 20000 and sha(model['checkpoint']) == model['sha256'] == checkpoint_sha
        evidence[str(proof_path)] = sha(proof_path)
        latencies, peaks, chunks = [], [], 0
        for shard in range(7):
            path = home / f'evaluation/{arm}/shard{shard}/status.json'
            state = json.loads(path.read_text())
            assert state['status'] == 'completed' and state['completed_trials'] == 20
            assert state['checkpoint_sha256'] == model['sha256']
            scheduler_ids.append(str(state['job_id']))
            latencies.extend(state['chunk_latency_seconds'])
            peaks.append(state['peak_torch_allocated_bytes'])
            evidence[str(path)] = sha(path)
        for case in plan['evaluation']['cases']:
            out = assets / 'rollouts' / arm / case['suite'] / case['case_id']
            metadata = json.loads((out / 'metadata.json').read_text())
            assert metadata['v35_completed' if own else 'v34_completed']
            assert metadata['status'] == 'completed' and metadata['reset_and_all_chunk_seeds_verified']
            assert metadata['checkpoint_sha256'] == model['sha256']
            assert metadata['protocol_sha256'] == protocol['identity_sha256']
            canonical = CONTROL_ASSETS / 'canonical_starts' / (case['case_id'] + '.json')
            guard = json.loads((out / 'canonical_start_guard.json').read_text())
            assert guard['passed'] and guard['actual'] == json.loads(canonical.read_text())
            assert json.loads((out / 'raw_initial_state_guard.json').read_text())['passed']
            reset = json.loads((out / 'reset.json').read_text())
            assert reset['counter'] == reset['reference_cache_entries_after'] == 0
            trace = [json.loads(line) for line in (out / 'action_trace.jsonl').read_text().splitlines()]
            assert len(trace) == (metadata['steps'] + 7) // 8
            assert all(row['chunk'] == index and row['counter_before'] == index
                and row['video_seed'] == 7 + index and row['action_seed'] == 8 + index
                for index, row in enumerate(trace))
            actions = np.load(out / 'actions.npy', allow_pickle=False)
            assert actions.shape == (metadata['steps'], 7) and np.isfinite(actions).all()
            assert list(out.glob('*.mp4'))
            chunks += len(trace)
            rows.append(dict(arm=arm, case_id=case['case_id'], task_index=case['task_index'],
                category=case['category'], suite=case['suite'],
                base_task_name=case['spec']['base_task_name'],
                variant=case['spec'].get('name', case['spec']['base_task_name']),
                init_state_id=case['spec']['init_state_id'], policy_seed=case['spec']['policy_seed'],
                success=int(metadata['success']), steps=metadata['steps'],
                termination=metadata.get('termination_reason', 'unavailable'),
                metadata=str(out / 'metadata.json'), checkpoint_sha256=model['sha256'],
                protocol_sha256=protocol['identity_sha256'], reused_control=not own))
        inference[arm] = dict(chunk_latency_median_seconds=float(np.median(latencies)) if latencies else None,
            chunk_latency_p95_seconds=float(np.percentile(latencies, 95)) if latencies else None,
            peak_torch_allocated_GiB=max(peaks) / 2**30, latency_samples=len(latencies),
            action_chunks=chunks, timing_covers_all_chunks=len(latencies) == chunks, online_teacher=False)
    assert len(rows) == len({(row['arm'], row['case_id']) for row in rows}) == 560
    jobs = json.loads((BASE / 'jobs.json').read_text())
    own_ids = {str(value) for value in job_entries(jobs).values()}
    own_ids.update(str(item['job']) for item in jobs.get('failed_attempts', []))
    ids = set(scheduler_ids) | own_ids
    raw = subprocess.check_output(['sacct', '-j', ','.join(sorted(ids)), '-n', '-P',
        '--format=JobIDRaw,State,ExitCode,ElapsedRaw,AllocTRES'], text=True)
    accounting = {line.split('|')[0]: line.split('|')[1:] for line in raw.splitlines()
                  if line.split('|')[0] in ids}
    assert all(accounting[job][:2] == ['COMPLETED', '0:0'] for job in scheduler_ids)
    gpu_cost = []
    for job in sorted(own_ids):
        state, exit_code, seconds, tres = accounting[job][:4]
        assert state.split()[0] not in ['RUNNING', 'PENDING', 'COMPLETING']
        gpu_count = next((int(value.split('=')[1]) for value in tres.split(',')
                          if value.startswith('gres/gpu=')), 0)
        gpu_cost.append(dict(job=job, state=state, exit_code=exit_code, elapsed_seconds=int(seconds),
                             gpus=gpu_count, gpu_hours=gpu_count * int(seconds) / 3600))
    totals, tasks = [], []
    for arm in models:
        for category in CATEGORIES + ['OOD']:
            cases = [row for row in rows if row['arm'] == arm and
                     (row['category'] == category or category == 'OOD' and row['suite'] != 'clean')]
            assert len(cases) == (20 if category == 'Clean' else 120 if category == 'OOD' else 40)
            totals.append(dict(arm=arm, category=category, successes=sum(row['success'] for row in cases),
                               trials=len(cases), percent=100 * np.mean([row['success'] for row in cases])))
            for task in range(10):
                selected = [row for row in cases if row['task_index'] == task]
                tasks.append(dict(arm=arm, category=category, task_index=task,
                                  successes=sum(row['success'] for row in selected), trials=len(selected)))
    resamples = np.random.default_rng(20261112).integers(0, 10, size=(10000, 10))
    pairs, paired_cases = [], []
    for control in ['cross_view', 'baseline', 'patch']:
        pairs.extend(paired_comparison(rows, 'projected', control, category, resamples)
                     for category in CATEGORIES + ['OOD'])
        reference = {row['case_id']: row for row in rows if row['arm'] == control}
        paired_cases.extend(dict(control=control, case_id=row['case_id'], category=row['category'],
            task_index=row['task_index'], method_success=row['success'],
            control_success=reference[row['case_id']]['success'],
            difference=row['success'] - reference[row['case_id']]['success'])
            for row in rows if row['arm'] == 'projected')
    safe_storage.BASE = BASE
    safe_storage.storage_check(20_000_000)
    folder = ASSETS / 'report'
    folder.mkdir(parents=True, exist_ok=True)
    for name, values in [('rollouts', rows), ('success_rates', totals), ('success_by_task', tasks),
                          ('paired_comparisons', pairs), ('paired_cases', paired_cases), ('gpu_cost', gpu_cost)]:
        csv_file(folder / (name + '.csv'), values)
    if not (BASE / 'results').exists():
        (BASE / 'results').symlink_to(folder, target_is_directory=True)
    result = dict(utc=now(), status='completed', scope='one-seed exposed visual development subset',
        new_rollouts=140, reused_control_rollouts=420, totals=totals, paired_comparisons=pairs,
        inference=inference, allocated_candidate_gpu_hours=sum(row['gpu_hours'] for row in gpu_cost),
        gpu_cost=gpu_cost, evidence=evidence, research_objective_requires_result_review=True)
    lines = ['# 动作优先辅助梯度投影的闭环结果', '',
        '本轮候选实际新增 140 条有效 rollout，复用三个 20,000 步对照的 420 条结果。后训练只使用 clean LIBERO-10。发布 C0 见过 libero_all。', '',
        '| 设置 | Clean | 光照 | 背景纹理 | 传感器 | OOD |', '|---|---|---|---|---|---|']
    for arm in models:
        cells = []
        for category in CATEGORIES + ['OOD']:
            value = next(row for row in totals if row['arm'] == arm and row['category'] == category)
            cells.append(f'{value["percent"]:.1f}% ({value["successes"]}/{value["trials"]})')
        lines.append('| ' + ' | '.join([arm, *cells]) + ' |')
    lines += ['', '主要方法对照为同预算原跨视角分支。逐案例新增成功、损失、任务 bootstrap 探索性区间和其他对照见 results/paired_comparisons.csv。', '',
        '这些案例属于已暴露开发清单，覆盖 LIBERO-10 对应的 LIBERO-Plus 视觉扰动子集。训练 seed 为一个，初始化与示范原始物理状态的重叠尚未排除。该结果的适用范围包含这些限制。', '',
        f'候选累计分配 {result["allocated_candidate_gpu_hours"]:.3f} GPU 小时，包含该候选的数值诊断、训练资格、完整训练、评测和已登记失败尝试。对照成本保留在 v34 原账目。', '',
        '逐案例 CSV 保留实际任务、扰动、初始化、终止字段和来源。推理延迟与峰值显存见 completion.json。全部策略的在线教师成本为零。', '']
    (BASE / 'REPORT.md').write_text('\n'.join(lines))
    write(BASE / 'completion.json', result)
    print(json.dumps(dict(status='completed', new_rollouts=140, reused_control_rollouts=420)), flush=True)


if __name__ == '__main__':
    main()
