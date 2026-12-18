"""Verify completed fixed-endpoint rollouts and report all paired outcomes."""
import json
import os
os.environ.setdefault('MPLCONFIGDIR', '/tmp/researcher_v34_matplotlib')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from v33.analyze import CATEGORIES, SHORT, csv_file
from .common import ASSETS, BASE, ROOT, load_plan, now, sha, storage_check, write
from .analyze_training import ARMS, LABELS, COLORS


def selected(rows, arm, category):
    return [row for row in rows if row['arm'] == arm and
            (row['category'] == category or category == 'OOD' and row['suite'] != 'clean')]


def paired_comparison(rows, arm, control, category, resamples):
    reference = {row['case_id']: row for row in rows if row['arm'] == control}
    cases = selected(rows, arm, category)
    differences = [row['success'] - reference[row['case_id']]['success'] for row in cases]
    means = np.array([np.mean([difference for row, difference in zip(cases, differences)
                              if row['task_index'] == task]) for task in range(10)])
    bounds = np.quantile(100 * means[resamples].mean(1), [.025, .975])
    return dict(arm=arm, control=control, category=category, trials=len(cases),
        wins=differences.count(1), losses=differences.count(-1), same=differences.count(0),
        net=sum(differences), difference_percentage_points=100 * np.mean(differences),
        task_bootstrap_low_pp=float(bounds[0]), task_bootstrap_high_pp=float(bounds[1]))


def main():
    plan = load_plan('training_plan.json')
    models = json.loads((BASE / 'evaluation_models.json').read_text())['models']
    assert set(models) == set(ARMS)
    rows, execution = [], {}
    for arm in ARMS:
        model = models[arm]
        assert model['step'] == 20000 and sha(model['checkpoint']) == model['sha256']
        proof = json.loads((BASE / 'verification' / f'{arm}_completed.json').read_text())
        assert proof['status'] == 'completed' and proof['checkpoint']['sha256'] == model['sha256']
        latency, peak = [], []
        for shard in range(7):
            status = json.loads((BASE / 'evaluation' / arm / f'shard{shard}/status.json').read_text())
            assert status['status'] == 'completed' and status['completed_trials'] == 20
            assert status['checkpoint_sha256'] == model['sha256']
            latency.extend(status['chunk_latency_seconds'])
            peak.append(status['peak_torch_allocated_bytes'])
        chunks = 0
        for case in plan['evaluation']['cases']:
            directory = ASSETS / 'rollouts' / arm / case['suite'] / case['case_id']
            metadata = json.loads((directory / 'metadata.json').read_text())
            assert metadata['v34_completed'] and metadata['status'] == 'completed'
            assert metadata['checkpoint_sha256'] == model['sha256']
            assert metadata['protocol_sha256'] == plan['identity_sha256']
            assert metadata['reset_and_all_chunk_seeds_verified']
            guard = json.loads((directory / 'canonical_start_guard.json').read_text())
            canonical = json.loads((ASSETS / 'canonical_starts' / (case['case_id'] + '.json')).read_text())
            assert guard['passed'] and guard['actual'] == canonical
            assert json.loads((directory / 'raw_initial_state_guard.json').read_text())['passed']
            reset = json.loads((directory / 'reset.json').read_text())
            assert reset['counter'] == reset['reference_cache_entries_after'] == 0
            trace = [json.loads(line) for line in (directory / 'action_trace.jsonl').read_text().splitlines()]
            assert len(trace) == (metadata['steps'] + 7) // 8
            assert all(row['chunk'] == index and row['counter_before'] == index and
                row['video_seed'] == 7 + index and row['action_seed'] == 8 + index
                for index, row in enumerate(trace))
            actions = np.load(directory / 'actions.npy', allow_pickle=False)
            assert actions.shape == (metadata['steps'], 7) and np.isfinite(actions).all()
            assert list(directory.glob('*.mp4'))
            chunks += len(trace)
            rows.append(dict(arm=arm, case_id=case['case_id'], task_index=case['task_index'],
                base_task_name=case['spec']['base_task_name'], category=case['category'], suite=case['suite'],
                variant=case['spec'].get('name', case['spec']['base_task_name']),
                init_state_id=case['spec']['init_state_id'], policy_seed=case['spec']['policy_seed'],
                success=int(metadata['success']), steps=metadata['steps'],
                termination=metadata.get('termination_reason', 'unavailable'),
                metadata=str(directory / 'metadata.json'), checkpoint_sha256=model['sha256'],
                protocol_sha256=plan['identity_sha256'], source='v34 exposed development subset'))
        execution[arm] = dict(chunk_latency_median_seconds=float(np.median(latency)),
            chunk_latency_p95_seconds=float(np.percentile(latency, 95)),
            peak_torch_allocated_GiB=max(peak) / 2**30, total_chunks=chunks,
            latency_samples=len(latency), timing_covers_all_chunks=len(latency) == chunks, online_teacher=False)
    assert len(rows) == len({(row['arm'], row['case_id']) for row in rows}) == 840
    totals, per_task = [], []
    for arm in ARMS:
        for category in CATEGORIES + ['OOD']:
            cases = selected(rows, arm, category)
            expected = 20 if category == 'Clean' else 120 if category == 'OOD' else 40
            assert len(cases) == expected
            total = sum(row['success'] for row in cases)
            totals.append(dict(arm=arm, category=category, successes=total,
                               trials=len(cases), percent=100 * total / len(cases)))
            for task in range(10):
                subset = [row for row in cases if row['task_index'] == task]
                per_task.append(dict(arm=arm, category=category, task_index=task,
                    successes=sum(row['success'] for row in subset), trials=len(subset)))
    resamples = np.random.default_rng(20261112).integers(0, 10, size=(10000, 10))
    pairs, pair_cases = [], []
    for control in ['baseline', 'patch']:
        reference = {row['case_id']: row for row in rows if row['arm'] == control}
        for arm in ARMS:
            if arm == control:
                continue
            pairs.extend(paired_comparison(rows, arm, control, category, resamples)
                         for category in CATEGORIES + ['OOD'])
            pair_cases.extend(dict(arm=arm, control=control, case_id=row['case_id'],
                category=row['category'], task_index=row['task_index'], method_success=row['success'],
                control_success=reference[row['case_id']]['success'],
                difference=row['success'] - reference[row['case_id']]['success'])
                for row in rows if row['arm'] == arm)
    storage_check(20_000_000)
    output = ASSETS / 'report'
    output.mkdir(exist_ok=True)
    if not (BASE / 'results').exists():
        (BASE / 'results').symlink_to(output, target_is_directory=True)
    for name, values in [('rollouts', rows), ('success_rates', totals), ('success_by_task', per_task),
                         ('paired_comparisons', pairs), ('paired_cases', pair_cases)]:
        csv_file(output / (name + '.csv'), values)
    figure, axes = plt.subplots(1, 4, figsize=(14, 4.4), sharey=True, layout='constrained')
    for axis, category, title in zip(axes, CATEGORIES, SHORT):
        values = [next(row['percent'] for row in totals if row['arm'] == arm and row['category'] == category) for arm in ARMS]
        bars = axis.bar(range(len(ARMS)), values, color=COLORS)
        axis.bar_label(bars, labels=[f'{value:.1f}%' for value in values], fontsize=7, padding=3)
        axis.set_xticks(range(len(ARMS)), LABELS, rotation=55, ha='right', fontsize=8)
        axis.set_ylim(0, 110)
        axis.set_title(title)
        axis.spines[['top', 'right']].set_visible(False)
    axes[0].set_ylabel('Success rate (%)')
    figure.suptitle('20,000 updates on clean LIBERO-10 · one seed · exposed LIBERO-Plus visual subset', fontsize=11)
    for suffix in ['png', 'pdf']:
        figure.savefig(output / ('success_rates.' + suffix), dpi=180)
    plt.close(figure)
    summary = dict(status='completed', utc=now(), valid_rollouts=840,
        plan_sha256=plan['identity_sha256'], totals=totals, paired=pairs, execution=execution,
        limitations=['one training seed', 'exposed development cases', 'visual subset of LIBERO-Plus',
            'released C0 saw libero_all', 'posttraining uses clean LIBERO-10 only',
            'task bootstrap excludes training-seed variance and multiple-comparison adjustment'],
        shared_storage=storage_check(), human_video_reviews=0)
    write(output / 'summary.json', summary)
    document = ['# 20,000 步 clean LIBERO-10 对齐实验', '',
        '六个固定端点均完成训练与独立数据覆盖检查，共完成 840 条有效闭环 rollout。每个设置包含 20 条 clean 和 120 条 LIBERO-Plus 视觉扰动开发案例。', '',
        '| 设置 | Clean | 光照 | 背景纹理 | 传感器 | OOD 合计 |', '|---|---|---|---|---|---|']
    for arm, label in zip(ARMS, LABELS):
        cells = []
        for category in CATEGORIES + ['OOD']:
            row = next(row for row in totals if row['arm'] == arm and row['category'] == category)
            cells.append(f"{row['percent']:.1f}% ({row['successes']}/{row['trials']})")
        document.append('| ' + ' | '.join([label, *cells]) + ' |')
    document += ['', '## 相对同预算对照的 OOD 得失', '',
        '| 方法 | 对照 | 新增成功 | 新增失败 | 净变化 |', '|---|---|---|---|---|']
    for pair in pairs:
        if pair['category'] == 'OOD':
            document.append(f"| {pair['arm']} | {pair['control']} | {pair['wins']} | {pair['losses']} | {pair['net']:+d}/120 |")
    document += ['', '## 解释范围', '',
        '结果来自一个训练 seed 和已暴露的开发案例。训练端点在本轮 OOD 评测前固定，所有模型使用相同案例与随机数规则。任务级配对 bootstrap 区间保存在表格中，训练 seed 间变异尚未测量。', '',
        '发布 C0 已见过 libero_all。本轮后训练使用 308 个 clean LIBERO-10 训练 episodes，71 个独立验证 episodes。原五分支接续各自前 2,000 步训练状态，加权分支独立从 C0 开始。实际覆盖、优化器和 RNG 恢复核验见 verification。', '',
        '关系蒸馏、跨视角软对应、时间阶段对齐均采用本项目定义的 Cosmos 改编。教师在训练中提供监督，执行阶段直接运行策略。动作敏感度加权为新增独立分支。', '',
        '[逐案例表](results/rollouts.csv) · [配对得失](results/paired_cases.csv) · [成功率图](results/success_rates.png) · [训练曲线](learning_progress.md) · [GPU 账本](gpu_accounting.json) · [恢复记录](recovery_findings.md)', '']
    (BASE / 'REPORT.md').write_text('\n'.join(document))
    write(output / 'artifact_hashes.json', {path.name: sha(path) for path in output.iterdir() if path.name != 'artifact_hashes.json'})
    print(json.dumps(dict(valid_rollouts=len(rows), totals=totals)))


if __name__ == '__main__':
    main()
