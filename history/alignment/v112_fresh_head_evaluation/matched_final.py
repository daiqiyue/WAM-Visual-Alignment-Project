"""Compute the full same-case native comparison after all GPU outcomes verify."""
import csv
import os
from pathlib import Path

from v33.common import now, sha, write
from v94_parallel_predictive_evaluation.full_results.audit import cluster_interval
from v94_parallel_predictive_evaluation.result_audit.audit import paired
from v100_native_relation_evaluation.audit import check_trial as audit_native
from v100_native_relation_evaluation.common import BASE as NATIVE, checked_plan as checked_native

from .audit import check_trial, read
from .common import BASE, checked_plan
from .matched_progress import collect


def indexed(path, arm):
    with path.open(newline='') as stream:
        rows = [r for r in csv.DictReader(stream) if r['arm'] == arm]
    result = {r['case_id']: r for r in rows}
    assert len(result) == len(rows) == 140
    return result


def compare(label, rows):
    arms = ('none', 'fresh_head')
    binary = [dict(r, arm=arm, success=r[f'{arm}_success']) for r in rows for arm in arms]
    difference = paired(binary, *arms)
    interval = cluster_interval(binary, *arms) if {r['task_index'] for r in rows} == set(range(10)) else None
    return dict(category=label, trials=len(rows), native_success=sum(r['none_success'] for r in rows),
                fresh_success=sum(r['fresh_head_success'] for r in rows), **difference,
                task_bootstrap_descriptive95_pp=interval)


def main():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    _, protocol = checked_plan()
    _, native_protocol = checked_native()
    assert protocol['cases'] == native_protocol['cases']
    results = BASE / 'full_results'
    complete = read(BASE / 'full_completed.json')
    stamp = Path(complete['summary'])
    assert stamp == results / 'summary.json' and sha(stamp) == complete['sha256']
    fresh = read(stamp)
    assert fresh['valid_rollouts'] == 140 and fresh['protocol_sha256'] == protocol['identity_sha256']
    old_receipt = read(NATIVE / 'full_completed.json')
    assert sha(old_receipt['summary']) == old_receipt['sha256']
    reference = read(old_receipt['summary'])
    assert reference['valid_rollouts'] == 420 and reference['protocol_sha256'] == native_protocol['identity_sha256']
    fresh_index = indexed(results / 'rollouts.csv', 'fresh_head')
    native_index = indexed(NATIVE / 'full_results/rollouts.csv', 'none')
    progress = collect()
    assert progress['audited_OOD'] == progress['planned_OOD'] == 120 and progress['GPU_completed_shards'] == list(range(1, 7))
    audited_ood = {r['case_id']: r for r in progress['rows']}
    rows = []
    for case in protocol['cases']:
        key = case['case_id']
        left, right = native_index[key], fresh_index[key]
        assert left['protocol_sha256'] == reference['protocol_sha256']
        assert right['protocol_sha256'] == fresh['protocol_sha256']
        assert right['checkpoint_sha256'] == fresh['checkpoint_sha256']
        if case['suite'] == 'clean':
            old = audit_native(Path(left['metadata']).parent, case,
                               dict(arm='none', sha256=left['checkpoint_sha256']), reference['protocol_sha256'])
            new = check_trial(Path(right['metadata']).parent, case,
                              dict(arm='fresh_head', step=20000, sha256=fresh['checkpoint_sha256']), fresh['protocol_sha256'])
            assert old['metadata_sha256'] == left['metadata_sha256'] and new['metadata_sha256'] == right['metadata_sha256']
            assert old['success'] == int(left['success']) and new['success'] == int(right['success'])
        else:
            paired_proof = audited_ood[key]
            assert paired_proof['metadata_sha256'] == right['metadata_sha256']
            assert paired_proof['baseline_success'] == int(left['success']) and paired_proof['success'] == int(right['success'])
        rows.append(dict(case_id=key, category=case['category'], suite=case['suite'], task_index=case['task_index'],
                         init_state_id=case['spec']['init_state_id'], none_success=int(left['success']),
                         fresh_head_success=int(right['success']), native_video=left['video'], fresh_video=right['video']))
    clean = [r for r in rows if r['suite']=='clean']
    ood = [r for r in rows if r['suite']=='plus']
    both_clean = {(r['task_index'], r['init_state_id']) for r in clean if r['none_success'] and r['fresh_head_success']}
    conditional = [r for r in ood if (r['task_index'],r['init_state_id']) in both_clean]
    assert len(conditional) == 6*len(both_clean)
    reports = [compare('Clean',clean), compare('OOD',ood)]
    reports.extend(compare(label,[r for r in ood if r['category']==label])
                   for label in ('Light Conditions','Background Textures','Sensor Noise'))
    conditioned = compare('OOD among shared clean successes', conditional)
    path = results / 'matched_native_trials.csv'
    with path.open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    scope = 'Single-seed architecture comparison on exposed development. Different training and head configurations. Conditional subsets are descriptive.'
    receipt = dict(utc=now(), CPU_job=os.environ['SLURM_JOB_ID'], status='native_and_fresh_all_140_cases_paired',
                   case_count=len(rows), pair_csv_sha256=sha(path), fresh_summary_sha256=sha(stamp),
                   native_summary_sha256=old_receipt['sha256'], rates=reports, matched_clean_success_contexts=len(both_clean),
                   fresh_protocol_sha256=fresh['protocol_sha256'], native_protocol_sha256=reference['protocol_sha256'],
                   same_initial_task_and_context_ood=conditioned, new_rollouts=0, new_training_updates=0, scope=scope)
    write(results / 'matched_native_comparison.json',receipt)
    note = ['# 完整原生基线配对', '', '| 范围 | 新动作头 | 原生动作头 | 配对净差 |',
            '|---|---:|---:|---:|']
    for row in [*reports,conditioned]:
        total = row['trials']
        note.append(f"| {row['category']} | {row['fresh_success']}/{total} | {row['native_success']}/{total} | {row['net_percentage_points']:+.1f} pp |")
    note += ['', '两套已训练策略使用完全相同的开发案例。最后一行只包含两个动作头都能在 clean 成功的任务和初始化。配对差异涉及动作头、输入层和训练设置。',
            '', '[逐案例](matched_native_trials.csv) · [审核汇总](matched_native_comparison.json)']
    (results/'matched_native_comparison.md').write_text('\n'.join(note)+'\n')
    print([(r['category'], r['fresh_success'], r['native_success'], r['trials']) for r in reports+[conditioned]],flush=True)


if __name__ == '__main__':
    main()
