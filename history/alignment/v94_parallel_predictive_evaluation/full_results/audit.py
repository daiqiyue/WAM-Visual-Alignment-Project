"""Audit actual fixed5000 artifacts; publish full rates only for all420 cases."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import numpy as np
from v33.common import ROOT, SHARED, sha, digest, write, now
from v94_parallel_predictive_evaluation.common import BASE, ASSETS, checked_plan
from v94_parallel_predictive_evaluation.result_audit.audit import check_trial, paired, read

HERE = Path(__file__).resolve().parent
ARMS = ('none', 'current', 'future')
CATEGORIES = ('Clean', 'Light Conditions', 'Background Textures', 'Sensor Noise', 'OOD')


def selection(rows, category):
    return [r for r in rows if (r['suite'] == 'plus' if category == 'OOD' else r['category'] == category)]


def sources():
    plan = read(HERE / 'plan.json')
    assert plan['identity_sha256'] == digest({k: v for k, v in plan.items() if k != 'identity_sha256'})
    for name, expected in plan['sources'].items():
        assert sha(ROOT / name) == expected, name
    return plan


def cluster_interval(rows, reference, arm):
    """Descriptive paired task bootstrap; not a multi-seed significance claim."""
    first = {r['case_id']: r for r in rows if r['arm'] == reference}
    second = {r['case_id']: r for r in rows if r['arm'] == arm}
    assert first.keys() == second.keys()
    task = []
    for index in range(10):
        keys = [k for k, r in first.items() if r['task_index'] == index]
        assert keys
        task.append(np.mean([second[k]['success'] - first[k]['success'] for k in keys]))
    rng = np.random.default_rng(20261119)
    draws = np.asarray(task)[rng.integers(0, 10, (10000, 10))].mean(axis=1) * 100
    return list(np.quantile(draws, [.025, .975]).astype(float))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--progress', action='store_true')
    args = parser.parse_args()
    assert not os.environ.get('CUDA_VISIBLE_DEVICES'), 'CPU analysis only'
    plan = sources()
    execution, protocol = checked_plan()
    training = read(ROOT / 'alignment/v93_parallel_predictive_main/completed.json')
    assert training['status'] == 'completed_all3_fixed5000_GPU_CPU_verified'
    assert training['plan_sha256'] == execution['training_plan_sha256']
    assert len(protocol['cases']) == 140
    rows, shards, missing = [], [], []
    for arm in ARMS:
        result = next(r for r in training['results'] if r['arm'] == arm)
        assert result['updates'] == result['selected_evaluation_step'] == 5000
        receipt = next(c['receipt'] for c in result['checkpoints'] if c['step'] == 5000)
        assert receipt['exact_training_resume_available']
        if not args.progress:
            assert sha(receipt['path']) == receipt['sha256']
        model = dict(arm=arm, sha256=receipt['sha256'])
        for shard in range(7):
            folder = BASE / 'evaluation' / arm / f'shard{shard}'
            status_path = folder / 'status.json'
            status = read(status_path) if status_path.exists() else {}
            if status.get('status') != 'completed':
                missing.append(dict(arm=arm, shard=shard, status=status.get('status', 'not run'),
                                    completed_trials=status.get('completed_trials', 0)))
                continue
            cases = protocol['cases'][20 * shard:20 * (shard + 1)]
            assert status['completed_trials'] == len(status['results']) == len(cases) == 20
            assert {r['case_id'] for r in status['results']} == {c['case_id'] for c in cases}
            assert status['execution_plan_sha256'] == execution['identity_sha256']
            assert status['protocol_sha256'] == protocol['identity_sha256']
            assert status['checkpoint_sha256'] == model['sha256']
            contract = read(folder / 'inference_contract.json')
            assert contract['status'] == 'completed_real_deployment_restore'
            assert contract['checkpoint_step'] == 5000 and contract['checkpoint_sha256'] == model['sha256']
            assert contract['teacher_and_loss_heads_removed'] and contract['loss_head_removal_physical_actions_exact']
            assert not contract['online_teacher'] and status['online_teacher'] is False
            assert status['renderer_probe']['all_four_exact'] and status['renderer_probe']['policy_actions'] == 0
            for case in cases:
                dest = ASSETS / 'rollouts' / arm / case['suite'] / case['case_id']
                row = check_trial(dest, case, model, protocol['identity_sha256'])
                recorded = next(r for r in status['results'] if r['case_id'] == case['case_id'])
                assert int(recorded['success']) == row['success'] and recorded['steps'] == row['steps']
                metadata, trial = read(dest / 'metadata.json'), read(dest / 'trial_contract.json')
                assert metadata['job_id'] == trial['started_job_id']
                row.update(actual_execution_GPU_job=metadata['job_id'], shard=shard,
                           selected_checkpoint_step=5000)
                timing = read(dest / 'policy_timing.json')['seconds']
                assert len(timing) == row['action_chunks'] and all(np.isfinite(t) and t > 0 for t in timing)
                row.update(mean_policy_chunk_seconds=float(np.mean(timing)),
                           total_resident_policy_seconds=float(np.sum(timing)))
                rows.append(row)
            shards.append(dict(arm=arm, shard=shard, GPU_job=status['GPU_job'],
                status_sha256=sha(status_path), inference_contract_sha256=sha(folder / 'inference_contract.json'),
                peak_torch_allocated_bytes=status['peak_torch_allocated_bytes'],
                elapsed_seconds=status['elapsed_seconds']))
    assert len(rows) == len({(r['arm'], r['case_id']) for r in rows})
    if args.progress:
        record = dict(status='completed_CPU_audit_of_completed_shards_only', utc=now(),
            CPU_job=os.environ.get('SLURM_JOB_ID'), analysis_plan_sha256=plan['identity_sha256'],
            audited_rollouts=len(rows), audited_OOD_rollouts=sum(r['suite'] == 'plus' for r in rows),
            per_arm={a: sum(r['arm'] == a for r in rows) for a in ARMS},
            missing_or_running_shards=missing, source_shards=shards, new_training_updates=0,
            full_rates_published=False, note='Running or failed shards are not counted as completed; no overall rate from a partial matrix.')
        write(HERE / ('progress_CPU_' + os.environ.get('SLURM_JOB_ID', 'local') + '.json'), record)
        print(json.dumps({k: record[k] for k in ('status', 'audited_rollouts', 'audited_OOD_rollouts', 'per_arm')}), flush=True)
        return
    assert not missing and len(shards) == 21 and len(rows) == 420, missing
    ledger = read(BASE / 'budget.json')
    assert not ledger['active']
    assert len(ledger['history']) == len({r['key'] for r in ledger['history']}) == 420
    counts, contrasts, task_counts = [], [], []
    for category in CATEGORIES:
        subset = selection(rows, category)
        n = 20 if category == 'Clean' else 120 if category == 'OOD' else 40
        for arm in ARMS:
            chosen = [r for r in subset if r['arm'] == arm]
            assert len(chosen) == n
            counts.append(dict(arm=arm, category=category, successes=sum(r['success'] for r in chosen),
                               trials=n, rate=sum(r['success'] for r in chosen) / n))
            for task in range(10):
                chosen_task = [r for r in chosen if r['task_index'] == task]
                assert len(chosen_task) == n // 10
                task_counts.append(dict(arm=arm, category=category, task_index=task,
                                        successes=sum(r['success'] for r in chosen_task), trials=len(chosen_task)))
        for reference, arm in [('none', 'current'), ('none', 'future'), ('current', 'future')]:
            contrast = paired(subset, reference, arm)
            contrast.update(category=category, task_bootstrap_descriptive_95_interval_pp=cluster_interval(subset, reference, arm))
            contrasts.append(contrast)
    for name, values in [('rollouts.csv', rows), ('rates.csv', counts), ('per_task.csv', task_counts)]:
        path = HERE / name
        assert not path.exists()
        with path.open('w') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(values[0]))
            writer.writeheader(); writer.writerows(values)
    accounting = subprocess.run(['sacct', '-j', '7164499,7164500,7164501,7166395,7166616,7166799',
        '-X', '-n', '-P', '--format=JobID,JobIDRaw,State,ExitCode,ElapsedRaw,AllocTRES,NodeList'],
        text=True, capture_output=True)
    write(HERE / 'allocation_accounting.json', dict(returncode=accounting.returncode,
        stdout=accounting.stdout, stderr=accounting.stderr,
        note='One allocated GPU per evaluation task. Includes loading, staging, guard failures and IO; not pure inference.'))
    summary = dict(status='completed_all420_fixed5000_development_CPU_verified', utc=now(),
        CPU_job=os.environ.get('SLURM_JOB_ID'), analysis_plan_sha256=plan['identity_sha256'],
        execution_plan_sha256=execution['identity_sha256'], protocol_sha256=protocol['identity_sha256'],
        counts=counts, contrasts=contrasts, source_shards=shards, valid_rollouts=420,
        valid_clean=60, valid_OOD=360, unique_completed_budget_trials=420,
        bootstrap=dict(seed=20261119, resamples=10000, units='ten paired task clusters',
                       interpretation='descriptive single-seed development uncertainty, not general significance'),
        scope='One training seed; previously exposed LIBERO10/Long development subset. Not full LIBERO-Plus or unseen final.',
        new_training_updates=0, online_teacher=False, automatic_training=False,
        old_native7500_is_historical_different_architecture_and_budget=True)
    assert not (HERE / 'summary.json').exists()
    write(HERE / 'summary.json', summary)
    lines = ['# 固定5000模型：完整开发评测', '', summary['scope'], '',
        '| 模型 | Clean | 光照 | 背景 | 传感器 | OOD |', '|---|---:|---:|---:|---:|---:|']
    for arm in ARMS:
        ordered = [next(r for r in counts if r['arm'] == arm and r['category'] == cat) for cat in CATEGORIES]
        lines.append('| ' + arm + ' | ' + ' | '.join(f"{r['successes']}/{r['trials']} ({100*r['rate']:.1f}%)" for r in ordered) + ' |')
    lines += ['', '全部计分案例通过实际动作数组、起点RGB/物理状态、counter/RNG、权重与协议来源核查。真实失败保留，0动作基础设施失败另记。']
    for r in [c for c in contrasts if c['category'] == 'OOD']:
        lo, hi = r['task_bootstrap_descriptive_95_interval_pp']
        lines.append(f"- {r['arm']} vs {r['reference_arm']}: {len(r['wins'])}胜/{len(r['losses'])}负，净{r['net_percentage_points']:+.2f}pp，任务bootstrap描述区间[{lo:+.2f},{hi:+.2f}]。")
    lines += ['', 'Clean与OOD不是同一套场景，差值描述控制退化，不是同状态因果对照。只有10任务/单训练seed的暴露开发子集；不宣称普遍显著性，不据此自动选择新checkpoint或追加训练。']
    (HERE / 'findings.md').write_text('\n'.join(lines) + '\n')
    write(BASE / 'all420_completed.json', dict(status=summary['status'], summary=str(HERE / 'summary.json'), sha256=sha(HERE / 'summary.json')))
    print(json.dumps(counts), flush=True)


if __name__ == '__main__':
    main()
