"""Read-only, audited-prefix observation; does not submit or rerun experiments.

Use only complete independently verified shards. Incomplete shards and reset
probes are never included in rollout counts. Store every snapshot separately.
"""
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / 'alignment/policy_reference_alignment'
ARMS = ('reference_control', 'reference_and_KV')
GROUPS = ('Clean', 'OOD', 'Light Conditions', 'Background Textures', 'Sensor Noise')


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def selected(row, group):
    return row['suite'] == 'plus' if group == 'OOD' else row['category'] == group


def write(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False)
        stream.write('\n')


def main():
    stamp = datetime.now(timezone.utc)
    out = BASE / 'progress_readback' / ('development_' + stamp.strftime('%Y%m%dT%H%M%SZ'))
    out.mkdir()
    (out / 'source_at_execution.py').write_bytes(Path(__file__).read_bytes())
    sources, counts = {}, {}
    locks = [BASE / name for name in ('REPORT_SOURCE_LOCK.json', 'INFERENCE_METRICS_LOCK.json')]
    locks += [BASE / 'training_plans' / (arm + '.json') for arm in ARMS]
    locks += [BASE / 'evaluations' / arm / 'development/plan.json' for arm in ARMS]
    for path in locks:
        lock = read(path)
        for name, expected in lock['sources'].items():
            actual = sha(ROOT / name)
            assert actual == expected, ('Locked source changed', name)
        sources[str(path)] = sha(path)
        counts[str(path.relative_to(BASE))] = len(lock['sources'])
    contract = read(BASE / 'development_contract.json')
    rows, shards, dispatches = [], {}, {}
    jobs = {'7287194', '7287300', '7287301', '7291500', '7291543', '7292023', '7292204'}
    for arm in ARMS:
        folder = BASE / 'evaluations' / arm / 'development'
        plan = read(folder / 'plan.json')
        dispatches[arm] = read(folder / 'dispatch.json')
        jobs.update(dispatches[arm]['jobs'].values())
        proofs = sorted(folder.glob('verified_shard*.json'))
        shards[arm] = []
        for proof in proofs:
            shard = int(proof.stem.removeprefix('verified_shard'))
            result = read(proof)
            assert result['eval_plan_sha256'] == plan['identity_sha256']
            assert len(result['rows']) == 20
            expected = contract['case_ids'][20 * shard:20 * (shard + 1)]
            assert [r['case_id'] for r in result['rows']] == expected
            for row in result['rows']:
                assert row['arm'] == arm
                assert row['protocol_sha256'] == contract['protocol_sha256']
                assert row['checkpoint_sha256'] == plan['point']['receipt']['sha256']
                assert sha(row['metadata']) == row['metadata_sha256']
            status_path = folder / f'shard{shard}' / ('GPU_' + result['job']) / 'status.json'
            status = read(status_path)
            assert status['status'] == 'completed'
            assert status['reset']['all_four_exact'] and status['IPC']['passed']
            qualification_path = status_path.parent / 'inference_metrics_qualification.json'
            qualification = read(qualification_path)
            assert qualification['status'] == 'completed_same_fixture_physical_actions_and_RNG_exact'
            assert qualification['teacher_and_reference_absent']
            assert qualification['counter_unchanged'] and qualification['Python_NumPy_Torch_CUDA_RNG_unchanged']
            sources.update({str(proof): sha(proof), str(status_path): sha(status_path),
                            str(qualification_path): sha(qualification_path)})
            jobs.add(result['job'])
            shards[arm].append(shard)
            rows.extend(result['rows'])
        assert shards[arm] == list(range(len(proofs))), 'Non-contiguous audited prefix'
    for name in ('recovery_eval_7291543', 'recovery_render_7292023'):
        path = BASE / name / 'GPU_submissions.jsonl'
        for line in path.read_text().splitlines():
            item = json.loads(line)
            if item['returncode'] == 0:
                job = item['stdout'].strip().split(';')[0]
                assert job.isdecimal()
                jobs.add(job)
    accounting_command = ['sacct', '-D', '-X', '-n', '-P', '-j', ','.join(sorted(jobs)),
                          '-o', 'JobIDRaw,State,ExitCode,ElapsedRaw,AllocTRES,NodeList,Start,End']
    raw = subprocess.check_output(accounting_command, text=True)
    (out / 'sacct_raw.txt').write_text(raw)
    allocations = []
    for line in raw.splitlines():
        fields = line.split('|')
        if len(fields) < 8 or fields[0] not in jobs:
            continue
        job, state, code, seconds, tres, node, start, end = fields[:8]
        item = dict(job=job, state=state, exit_code=code, seconds=int(seconds),
                    alloc_tres=tres, node=node, start=start, end=end)
        if tres:
            resources = dict(part.split('=', 1) for part in tres.split(','))
            assert resources.get('gres/gpu') == '1', item
            item['allocated_GPUs'] = 1
        else:
            # Pending jobs have requested a GPU but have no allocation yet.
            # Never invent an allocated device or charge them as completed.
            assert int(seconds) == 0 and state in ('PENDING', 'CANCELLED', 'FAILED'), item
            item['allocated_GPUs'] = 0
        allocations.append(item)
    terminal = [a for a in allocations if a['state'] in ('COMPLETED', 'FAILED', 'CANCELLED', 'TIMEOUT', 'REQUEUED', 'NODE_FAIL')]
    completed_seconds = sum(a['seconds'] for a in terminal)
    metrics = []
    for arm in ARMS:
        for group in GROUPS:
            group_rows = [r for r in rows if r['arm'] == arm and selected(r, group)]
            metrics.append(dict(arm=arm, group=group, successes=sum(r['success'] for r in group_rows),
                                trials=len(group_rows), success_rate=sum(r['success'] for r in group_rows) / len(group_rows) if group_rows else None))
    paired = {}
    maps = {arm: {r['case_id']: r for r in rows if r['arm'] == arm} for arm in ARMS}
    common = [case for case in contract['case_ids'] if all(case in maps[arm] for arm in ARMS)]
    for group in GROUPS:
        cases = [case for case in common if selected(maps[ARMS[0]][case], group)]
        wins = [case for case in cases if maps[ARMS[1]][case]['success'] > maps[ARMS[0]][case]['success']]
        losses = [case for case in cases if maps[ARMS[1]][case]['success'] < maps[ARMS[0]][case]['success']]
        paired[group] = dict(trials=len(cases), alignment_wins=wins, alignment_losses=losses,
                             net_percentage_points=100 * (len(wins) - len(losses)) / len(cases) if cases else None)
    context_path = BASE / 'initialization_context/historical_CPU_7290311/summary.json'
    historical = read(context_path)
    sources[str(context_path)] = sha(context_path)
    context_prefix = []
    for arm in ARMS:
        available = {r['case_id'] for r in rows if r['arm'] == arm}
        for old_arm in ('common_v184_10000', 'contact_native_15k', 'kv_weight_stronger'):
            for group in GROUPS:
                same = [r for r in historical['rows'] if r['arm'] == old_arm and r['case_id'] in available and selected(r, group)]
                context_prefix.append(dict(prefix_of=arm, old_arm=old_arm, group=group,
                                           successes=sum(r['success'] for r in same), trials=len(same)))
    summary = dict(utc=stamp.isoformat(), status='completed_readonly_prefix_snapshot',
                   training_updates_each=5000, model_or_protocol_edits=0, new_GPU_calls=0,
                   audited_shards=shards, total_audited_new_rollouts=len(rows), metrics=metrics,
                   paired_new_arms_on_identical_available_cases=paired,
                   old_results_on_identical_prefix=context_prefix, dispatches=dispatches,
                   locked_source_counts=counts, source_SHA256=sources,
                   GPU_allocations=allocations, selected_terminal_GPU_seconds=completed_seconds,
                   selected_terminal_GPU_hours=completed_seconds / 3600,
                   cost_scope='Qualification + both main training allocations including requeues + current study evaluation attempts and 129s renderer diagnostic. Excludes running/pending allocations, reused prior policies, prior reference primitive, legacy full-head codec and unrelated studies.',
                   scope='Single seed, fixed exposed development prefix; not full/unseen LIBERO-Plus. Unequal prefixes are not a causal comparison. Failed zero-policy infrastructure and reset probes are not rollouts.')
    write(out / 'summary.json', summary)
    if rows:
        columns = ['arm', 'case_id', 'suite', 'category', 'task_index', 'success', 'steps',
                   'termination_reason', 'checkpoint_sha256', 'protocol_sha256', 'metadata', 'video']
        with (out / 'audited_rollouts.csv').open('x', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=columns, extrasaction='ignore')
            writer.writeheader()
            writer.writerows(rows)
    lines = ['# 固定配对开发评测：只读进度', '', stamp.isoformat(), '',
             '两组5000新增更新均已完成并独立审核。仅统计已完成原严格reset、IPC和逐案例审核的整分片。', '',
             '| 设置 | Clean | OOD已审核前缀 | 光照 | 背景 | 传感器 |', '|---|---|---|---|---|---|']
    for arm in ARMS:
        values = [m for m in metrics if m['arm'] == arm]
        lines.append('|' + arm + '|' + '|'.join(f"{m['successes']}/{m['trials']} ({100*m['success_rate']:.1f}%)" if m['trials'] else 'unavailable' for m in values) + '|')
    lines += ['', f'已审核新增rollout：{len(rows)}/280。未完成分片不计入分母；不同进度不能直接比较。',
              '', '新组在相同已审核案例上的配对：`' + json.dumps(paired, ensure_ascii=False) + '`。',
              '', f'本研究已终态GPU allocations合计{completed_seconds}秒（{completed_seconds/3600:.6f} GPUh），含失败及诊断；完整范围及原始sacct见summary.json/sacct_raw.txt。运行中的分配费用不假装已完成。',
              '', '共同起点v18410k含此前clean腕部定位监督；不是原发布C0。原动作DiT、784位置、两相机、动作协议保持，教师/reference只在训练使用。全部模型/评测/报告锁已重新核对。',
              '', '这里只报告进度；尚未全部完成时，不由loss或局部成功数推断可信OOD收益，也不改变原锁定终点、案例和参数。']
    (out / 'findings.md').write_text('\n'.join(lines) + '\n')
    print(json.dumps(dict(snapshot=str(out), audited_new_rollouts=len(rows), metrics=metrics), ensure_ascii=False))


if __name__ == '__main__':
    main()
