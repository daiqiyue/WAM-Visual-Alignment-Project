"""Read-only paired summaries of contiguous, already verified rollout shards.

No simulator/model calls, new case selection, or result rewriting. Actual failed
GPU allocations are included in cost, never inserted as policy failures.
"""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess

BASE = Path(__file__).resolve().parents[1]
ROOT = BASE.parent.parent
OLD = BASE.parent / 'native_kv_alignment_followup'
NATIVE = ROOT / 'alignment/v216_contact_direct/development/matched_native'
PARENT = ROOT / 'alignment/v184_query_free_wrist_policy/development/verified_paired_10k_clean20_plus120.json'
RECOVERY = BASE / 'renderer_reset_recovery_7282034'
ARMS = ('common_10k', 'matched_native', 'weight_001', 'weight_01')
GROUPS = ('Clean', 'OOD', 'Light Conditions', 'Background Textures', 'Sensor Noise')


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--through-shard', type=int, choices=range(1, 7), required=True)
    through = parser.parse_args().through_shard
    science = read(BASE / 'segmented_plan.json')
    assert all(sha(ROOT / path) == value for path, value in science['sources'].items())
    ep = read(BASE / 'development/plan.json')
    contract = read(BASE / 'development_contract.json')
    assert ep['cases'] == contract['case_ids'] and len(ep['cases']) == 140
    expected = ep['cases'][:20 * (through + 1)]
    low_endpoint_path = OLD / 'training_verified.json'
    low_endpoint = read(low_endpoint_path)['result']['checkpoint']['sha256']
    checkpoints = dict(common_10k=science['initialization']['receipt']['sha256'],
                       matched_native=science['matched_native_endpoint']['receipt']['sha256'],
                       weight_001=low_endpoint, weight_01=ep['point']['receipt']['sha256'])
    inputs = [BASE / 'segmented_plan.json', BASE / 'development/plan.json',
              BASE / 'development_contract.json', low_endpoint_path, Path(__file__)]
    arms, new_jobs = {}, []
    for arm, directory in (('weight_01', BASE / 'development'),
                           ('weight_001', OLD / 'development'),
                           ('matched_native', NATIVE)):
        rows = []
        for index in range(through + 1):
            source = directory / f'verified_shard{index}.json'
            proof = read(source)
            assert [r['case_id'] for r in proof['rows']] == expected[index * 20:(index + 1) * 20]
            if arm == 'weight_01':
                assert proof['eval_plan_sha256'] == ep['identity_sha256']
                new_jobs.append(proof['job'])
            rows.extend(dict(row, input_source=str(source)) for row in proof['rows'])
            inputs.append(source)
        assert len(rows) == len(expected)
        assert all(r['checkpoint_sha256'] == checkpoints[arm] and
                   r['protocol_sha256'] == ep['protocol'] for r in rows)
        arms[arm] = rows
    parent = read(PARENT)
    assert parent['checkpoints']['candidate'] == checkpoints['common_10k']
    lookup = {r['case_id']: r for r in parent['rows']}
    arms['common_10k'] = [dict(
        case_id=case, success=lookup[case]['candidate'], steps=lookup[case]['candidate_steps'],
        suite=lookup[case]['suite'], category=lookup[case]['category'],
        task_index=lookup[case]['task_index'], input_source=str(PARENT),
        checkpoint_sha256=checkpoints['common_10k'],
        protocol_sha256=lookup[case]['protocol_sha256']) for case in expected]
    assert all(r['protocol_sha256'] == ep['protocol'] for r in arms['common_10k'])
    inputs.append(PARENT)
    counts, paired = {}, {}
    for group in GROUPS:
        select = lambda row: row['suite'] == 'plus' if group == 'OOD' else row['category'] == group
        selected = {arm: [r for r in rows if select(r)] for arm, rows in arms.items()}
        counts[group] = {arm: dict(successes=sum(r['success'] for r in rows), cases=len(rows))
                         for arm, rows in selected.items()}
        paired[group] = {}
        for control in ('matched_native', 'weight_001', 'common_10k'):
            new, prior = selected['weight_01'], selected[control]
            assert [r['case_id'] for r in new] == [r['case_id'] for r in prior]
            paired[group][control] = dict(
                wins=[n['case_id'] for n, old in zip(new, prior) if n['success'] and not old['success']],
                losses=[n['case_id'] for n, old in zip(new, prior) if not n['success'] and old['success']])
    failed_job = read(RECOVERY / 'archive.json')['failed_GPU']
    failed_runtime = read(BASE / f'development/shard2/GPU_{failed_job}/status.json')
    assert failed_runtime['status'] == 'infrastructure_error' and failed_runtime['results'] == []
    inputs += [RECOVERY / 'archive.json', BASE / f'development/shard2/GPU_{failed_job}/status.json',
               RECOVERY / 'controller_admission.json']
    raw = subprocess.check_output([
        'sacct', '-X', '-n', '-P', '-j', ','.join(new_jobs + [failed_job]),
        '-o', 'JobIDRaw,State,ExitCode,ElapsedRaw,AllocTRES'], text=True)
    allocations = {}
    for line in raw.splitlines():
        if not line.strip():
            continue
        job, state, exit_code, seconds, tres = line.split('|')
        resources = dict(x.split('=', 1) for x in tres.split(',') if '=' in x)
        assert resources['gres/gpu'] == '1'
        assert (state, exit_code) == (('FAILED', '1:0') if job == failed_job else ('COMPLETED', '0:0'))
        allocations[job] = dict(state=state, exit_code=exit_code, actual_GPU_seconds=int(seconds),
                                AllocTRES=tres, scored_rollouts=0 if job == failed_job else 20)
    assert set(allocations) == set(new_jobs + [failed_job])
    learning_pointer = read(BASE / 'learning_review/LATEST.json')
    learning_path = Path(learning_pointer['path']) / 'summary.json'
    assert sha(learning_path) == learning_pointer['summary_sha256']
    training_seconds = read(learning_path)['costs']['completed_training_related_gpu_seconds']
    inputs += [BASE / 'learning_review/LATEST.json', learning_path]
    evaluation_seconds = sum(row['actual_GPU_seconds'] for row in allocations.values())
    stamp = datetime.now(timezone.utc)
    out = BASE / 'progress_readback' / f'fixed_prefix_OOD{through * 20:03d}_{stamp:%Y%m%dT%H%M%SZ}'
    out.mkdir()
    (out / 'sacct_allocations.txt').write_text(raw)
    summary = dict(
        utc=stamp.isoformat(), through_shard=through, completed_new_rollouts=len(expected),
        fixed_total_rollouts=140, verified_OOD_rollouts=through * 20,
        remaining_OOD_rollouts=120 - through * 20, counts=counts, paired=paired,
        fixed_case_prefix=expected, checkpoints=checkpoints, protocol=ep['protocol'],
        evaluation_plan=ep['identity_sha256'],
        completed_new_evaluation_allocations=allocations,
        completed_evaluation_GPU_seconds_including_failed_reset=evaluation_seconds,
        completed_training_related_GPU_seconds=training_seconds,
        combined_completed_study_GPU_hours=(evaluation_seconds + training_seconds) / 3600,
        cost_scope='Completed selected-prefix allocations plus recorded failed reset and this weight0.01 training. Other valid shards outside the selected prefix, running allocations, reused controls and prior studies excluded; not whole-project cost.',
        OOD_task_indices=sorted({r['task_index'] for r in arms['weight_01'] if r['suite'] == 'plus'}),
        input_sources={str(path): sha(path) for path in inputs},
        source_science_hashes_verified=len(science['sources']),
        additional_GPU_calls=0, new_training_updates=0, new_rollouts_by_analysis=0,
        scope='One training seed; contiguous prefix of locked exposed LIBERO10/Long Plus visual development cases, not unseen final/full benchmark.',
        decision='Complete the fixed120 OOD cases; no case/checkpoint selection or extra training from prefix results.')
    (out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    fields = ['case_id', 'suite', 'category', 'task_index', 'method', 'success', 'steps',
              'checkpoint_sha256', 'protocol_sha256', 'input_source']
    with (out / 'paired_cases.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for arm in ARMS:
            for row in arms[arm]:
                writer.writerow({key: arm if key == 'method' else row[key] for key in fields})
    lines = [f'# 固定开发清单：已审核OOD {through * 20}/120', '',
             '| 范围 | 共同10k | 匹配无新增KV | KV0.001 | KV0.01 |',
             '|---|---:|---:|---:|---:|']
    for group in GROUPS:
        values = counts[group]
        lines.append('| ' + group + ' | ' + ' | '.join(
            f"{100 * values[a]['successes'] / values[a]['cases']:.1f}% ({values[a]['successes']}/{values[a]['cases']})"
            for a in ARMS) + ' |')
    for group in ('Clean', 'OOD'):
        lines += ['', group + '逐案例配对（新权重0.01）：']
        for control in ('matched_native', 'weight_001', 'common_10k'):
            pair = paired[group][control]
            lines += [f"- 对{control}：新增成功{len(pair['wins'])}，失去成功{len(pair['losses'])}。",
                      '  新增：' + (', '.join(pair['wins']) or '无') + '；失去：' +
                      (', '.join(pair['losses']) or '无') + '。']
    lines += ['', f'本前缀已完成的新评测GPU费用{evaluation_seconds}秒，含reset失败{allocations[failed_job]["actual_GPU_seconds"]}秒；'
              f'训练相关{training_seconds}秒；已完成分配合计{(training_seconds + evaluation_seconds) / 3600:.5f}GPU小时。'
              '尚在运行的分配不假称完成，不计复用控制为新seed或新GPU费用。', '',
              f'已审核新增{len(expected)}/140例；剩余{120 - through * 20}个OOD。保持全部连续案例，不跳过不利结果。'
              '该开发集已暴露，单训练seed；辅助loss或前缀成功率不代表普遍鲁棒性。', '',
              '[逐案例CSV](paired_cases.csv) · [来源SHA、全部配对及实际费用](summary.json)。', '']
    (out / 'findings.md').write_text('\n'.join(lines))
    print(json.dumps(dict(path=str(out), counts=counts, completed_evaluation_GPU_seconds=evaluation_seconds)))


if __name__ == '__main__':
    main()
