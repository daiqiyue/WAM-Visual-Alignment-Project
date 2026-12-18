"""Strict all80-case paired report, keeping policy failures and all videos."""
import csv
import json
from pathlib import Path
import subprocess
from v33.common import now, sha, write
from v34 import safe_storage
from .evaluate_continuation import BASE, ASSETS, ARMS, load_plan, validate_result


def main():
    assert not (BASE / 'continuation_evaluation_completion.json').exists()
    plan = load_plan()
    jobs = json.loads((BASE / 'continuation_evaluation_jobs.json').read_text())
    assert len(jobs) == 8
    ids = {str(j) for j in jobs.values()}
    raw = subprocess.check_output(['sacct', '-j', ','.join(sorted(ids)), '-n', '-P',
        '--format=JobIDRaw,State,ExitCode,ElapsedRaw'], text=True, timeout=45)
    states = {p[0]: dict(state=p[1], exit_code=p[2], seconds=int(p[3]))
        for line in raw.splitlines() if (p := line.split('|'))[0] in ids}
    assert set(states) == ids and all(s['state'] == 'COMPLETED' and s['exit_code'] == '0:0' for s in states.values())
    cases = {c['case_id']: c for c in plan['cases']}
    rows, evidence, guards, latencies, peaks = [], {}, {}, {}, {}
    for arm in ARMS:
        model = dict(arm=arm, **plan['models'][arm])
        seen = set(); latencies[arm] = []; peaks[arm] = []
        for shard in range(4):
            path = BASE / 'evaluation' / arm / f'shard{shard}/status.json'
            status = json.loads(path.read_text())
            assert status['status'] == 'completed' and status['completed_trials'] == 10
            assert status['plan_sha256'] == plan['identity_sha256'] and status['checkpoint_sha256'] == model['sha256']
            assert str(status['job_id']) == str(jobs[f'{arm}_shard{shard}'])
            assert status['inference_contract']['alignment_projector_retained']
            assert status['inference_contract']['label_teacher_absent']
            evidence[str(path)] = sha(path); peaks[arm].append(status['peak_torch_allocated_bytes'])
            for record in status['results']:
                case_id = record['case_id']; assert case_id not in seen; seen.add(case_id)
                path = Path(record['metadata']); result = json.loads(path.read_text()); case = cases[case_id]
                validate_result(path.parent, result, case, model, plan)
                assert result['v39_completed'] and result['checkpoint_sha256'] == model['sha256']
                video = path.parent / 'simulator_rollout.mp4'; assert video.is_file() and video.stat().st_size > 0
                guards[arm, case_id] = json.loads((path.parent / 'canonical_start_guard.json').read_text())['actual']
                rows.append(dict(arm=arm, case_id=case_id, task_index=case['task_index'], category=case['category'],
                    success=int(result['success']), steps=result['steps'], metadata=str(path), video=str(video),
                    checkpoint_sha256=model['sha256'], source='new v39 exposed visual development'))
                evidence[str(path)] = sha(path)
                timing = path.parent / 'policy_timing.json'
                if timing.exists():
                    values = json.loads(timing.read_text())['seconds']
                    assert len(values) == (result['steps'] + 7) // 8
                    latencies[arm].extend(values); evidence[str(timing)] = sha(timing)
        assert seen == set(cases)
    for case_id in cases:
        assert guards[ARMS[0], case_id] == guards[ARMS[1], case_id], ('Unpaired starting physics/RGB', case_id)
    keyed = {(r['arm'], r['case_id']): r for r in rows}
    rates, pairs = [], []
    groups = ['Clean', 'Light Conditions', 'Background Textures', 'Sensor Noise', 'OOD']
    for group in groups:
        selected = [c for c in plan['cases'] if (c['category'] != 'Clean' if group == 'OOD' else c['category'] == group)]
        for arm in ARMS:
            wins = sum(keyed[arm, c['case_id']]['success'] for c in selected)
            rates.append(dict(arm=arm, category=group, successes=wins, trials=len(selected), success_percent=100*wins/len(selected)))
        wins = [c['case_id'] for c in selected if keyed[ARMS[1], c['case_id']]['success'] > keyed[ARMS[0], c['case_id']]['success']]
        losses = [c['case_id'] for c in selected if keyed[ARMS[1], c['case_id']]['success'] < keyed[ARMS[0], c['case_id']]['success']]
        pairs.append(dict(category=group, wins=len(wins), losses=len(losses), net_successes=len(wins)-len(losses),
            trials=len(selected), win_case_ids=wins, loss_case_ids=losses))
    safe_storage.BASE = BASE; safe_storage.storage_check(10_000_000)
    output = ASSETS / 'continuation_results'; output.mkdir(parents=True, exist_ok=False)
    (BASE / 'continuation_results').symlink_to(output, target_is_directory=True)
    for name, values in [('rollouts', rows), ('success_rates', rates)]:
        with (output / (name + '.csv')).open('w') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(values[0])); writer.writeheader(); writer.writerows(values)
    result = dict(status='completed', utc=now(), new_valid_rollouts=80, rates=rates, pairs=pairs,
        plan_sha256=plan['identity_sha256'], evidence_sha256=evidence, scheduler=states,
        allocated_new_evaluation_GPU_hours=sum(s['seconds'] for s in states.values()) / 3600,
        latency_seconds=latencies, peak_allocated_bytes=peaks,
        initially_physics_RGB_and_RNG_rule_paired=True, same_states_after_actions_not_claimed=True,
        no_general_or_significance_claim=True, interpretation=plan['interpretation'])
    write(output / 'summary.json', result)
    write(output / 'paired_cases.json', pairs)
    write(BASE / 'continuation_evaluation_completion.json', dict(status='completed', utc=now(),
        new_valid_rollouts=80, summary=str(output / 'summary.json'), summary_sha256=sha(output / 'summary.json')))
    lines = ['# 动作必经768维P：同结构20k闭环比较', '',
        '| 方法 | Clean | 光照 | 背景 | 传感器 | OOD |', '|---|---|---|---|---|---|']
    for arm in ARMS:
        values = [next(r for r in rates if r['arm'] == arm and r['category'] == g) for g in groups]
        lines.append('| ' + arm + ' | ' + ' | '.join(f"{r['success_percent']:.1f}% ({r['successes']}/{r['trials']})" for r in values) + ' |')
    lines += ['', '一个seed、已暴露的LIBERO-10/Long视觉开发子集。教师仅训练时监督，推理两组都保留P；不以此声明普遍显著收益。所有真实step-limit失败保留。', '',
        '[全部80案例/录像](continuation_results/rollouts.csv) · [配对得失](continuation_results/paired_cases.json) · [完整证据](continuation_results/summary.json)', '']
    (BASE / 'continuation_evaluation_findings.md').write_text('\n'.join(lines))


if __name__ == '__main__':
    main()
