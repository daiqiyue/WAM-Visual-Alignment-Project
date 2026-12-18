"""All280 new trials and280 reused controls; retain every paired outcome."""
import csv
import json
from pathlib import Path
import subprocess
from v34 import safe_storage
from ..common import BASE, ARMS, now, sha, write
from .evaluate import ASSETS, load_plan, validate_result


def main():
    assert not (BASE / 'evaluation_completion.json').exists()
    plan = load_plan()
    jobs = json.loads((BASE / 'evaluation_jobs.json').read_text())
    assert len(jobs) == 14
    ids = {str(j) for j in jobs.values()}
    raw = subprocess.check_output(['sacct', '-j', ','.join(sorted(ids)), '-n', '-P',
                                  '--format=JobIDRaw,State,ExitCode,ElapsedRaw'], text=True, timeout=45)
    states = {p[0]: dict(state=p[1], exit_code=p[2], seconds=int(p[3]))
              for line in raw.splitlines() if (p := line.split('|'))[0] in ids}
    assert set(states) == ids and all(v['state'] == 'COMPLETED' and v['exit_code'] == '0:0' for v in states.values())
    cases = {c['case_id']: c for c in plan['cases']}
    rows, evidence, starts = [], {}, {}
    for arm in ARMS:
        model = dict(arm=arm, **plan['models'][arm])
        for shard in range(7):
            path = BASE / 'evaluation' / arm / f'shard{shard}/status.json'
            status = json.loads(path.read_text())
            assert status['status'] == 'completed' and status['completed_trials'] == 20
            assert status['plan_sha256'] == plan['identity_sha256']
            assert str(status['job_id']) == str(jobs[f'{arm}_shard{shard}'])
            evidence[str(path)] = sha(path)
            for record in status['results']:
                case = cases[record['case_id']]
                path = Path(record['metadata']); result = json.loads(path.read_text())
                validate_result(path.parent, result, case, model, plan)
                assert result['v56_completed'] and result['checkpoint_sha256'] == model['sha256']
                start = json.loads((path.parent / 'canonical_start_guard.json').read_text())['actual']
                if case['case_id'] in starts:
                    assert starts[case['case_id']] == start
                starts[case['case_id']] = start
                video = path.parent / 'simulator_rollout.mp4'
                assert video.exists() and video.stat().st_size > 0
                rows.append(dict(arm=arm, case_id=case['case_id'], task_index=case['task_index'],
                    category=case['category'], success=int(result['success']), steps=result['steps'],
                    metadata=str(path), video=str(video), checkpoint_sha256=model['sha256'], source='new v56 exposed development'))
                evidence[str(path)] = sha(path)
    assert len(rows) == 280 and len(starts) == 140
    for arm, references in plan['reference_pairs'].items():
        for case_id, reference in references.items():
            path = Path(reference['metadata'])
            assert sha(path) == reference['metadata_sha256']
            result = json.loads(path.read_text())
            assert result['status'] == 'completed' and result['v34_completed']
            assert result['checkpoint_sha256'] == reference['checkpoint_sha256']
            guard = path.parent / 'canonical_start_guard.json'
            assert sha(guard) == reference['guard_sha256']
            assert json.loads(guard.read_text())['actual'] == starts[case_id]
            case = cases[case_id]
            rows.append(dict(arm=arm, case_id=case_id, task_index=case['task_index'], category=case['category'],
                success=int(result['success']), steps=result['steps'], metadata=str(path), video=reference['video'],
                checkpoint_sha256=reference['checkpoint_sha256'], source='reused v34 matched20k control'))
            evidence[str(path)] = sha(path)
    keyed = {(r['arm'], r['case_id']): r for r in rows}
    assert len(keyed) == 560
    groups = ['Clean', 'Light Conditions', 'Background Textures', 'Sensor Noise', 'OOD']
    rates, pairs = [], []
    for category in groups:
        selected = [c for c in cases.values() if (c['category'] != 'Clean' if category == 'OOD' else c['category'] == category)]
        for arm in ['baseline', 'patch', *ARMS]:
            successes = sum(keyed[arm, c['case_id']]['success'] for c in selected)
            rates.append(dict(arm=arm, category=category, successes=successes, trials=len(selected), percent=100 * successes / len(selected)))
        for candidate, reference in [('motion_attention', 'uniform_attention'), ('motion_attention', 'patch'),
                                      ('motion_attention', 'baseline'), ('uniform_attention', 'patch'), ('uniform_attention', 'baseline')]:
            wins = [c['case_id'] for c in selected if keyed[candidate, c['case_id']]['success'] > keyed[reference, c['case_id']]['success']]
            losses = [c['case_id'] for c in selected if keyed[candidate, c['case_id']]['success'] < keyed[reference, c['case_id']]['success']]
            pairs.append(dict(candidate=candidate, reference=reference, category=category, wins=len(wins), losses=len(losses),
                              net_successes=len(wins) - len(losses), trials=len(selected), win_case_ids=wins, loss_case_ids=losses))
    safe_storage.BASE = BASE
    safe_storage.storage_check(5_000_000)
    output = ASSETS / 'results'
    output.mkdir(parents=True, exist_ok=False)
    (BASE / 'results').symlink_to(output, target_is_directory=True)
    for name, values in [('rollouts', rows), ('success_rates', rates)]:
        with (output / (name + '.csv')).open('w') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(values[0])); writer.writeheader(); writer.writerows(values)
    write(output / 'paired_cases.json', pairs)
    value = dict(status='completed', utc=now(), new_valid_rollouts=280, reused_control_rollouts=280,
                 rates=rates, pairs=pairs, evidence_sha256=evidence, plan_sha256=plan['identity_sha256'], scheduler=states,
                 new_evaluation_GPU_hours=sum(v['seconds'] for v in states.values()) / 3600,
                 initially_paired_physics_RGB_and_RNG_rule=True, trajectories_not_claimed_identical_after_actions=True,
                 scope=plan['scope'], interpretation=plan['interpretation'], one_seed_exposed_subset_only=True,
                 no_automatic_more_training=True)
    write(output / 'summary.json', value)
    write(BASE / 'evaluation_completion.json', dict(status='completed', utc=now(), new_valid_rollouts=280,
          reused_control_rollouts=280, summary=str(output / 'summary.json'), summary_sha256=sha(output / 'summary.json')))
    lines = ['# 两组动作读取位置对齐：20k开发闭环结果', '', '| 方法 | Clean | 光照 | 背景 | 传感器 | OOD |', '|---|---|---|---|---|---|']
    for arm in ['baseline', 'patch', *ARMS]:
        values = [next(r for r in rates if r['arm'] == arm and r['category'] == g) for g in groups]
        lines.append('| ' + arm + ' | ' + ' | '.join(f"{r['percent']:.1f}% ({r['successes']}/{r['trials']})" for r in values) + ' |')
    lines += ['', '这是一个训练seed、已暴露的LIBERO10/Long三视觉类别开发子集；不是完整LIBERO-Plus或未见测试。保留所有配对新增成功/失败，不能从loss变化推断控制收益。', '',
              '[逐案例和所有录像](results/rollouts.csv) · [全部配对](results/paired_cases.json) · [来源与实际成本](results/summary.json)']
    (BASE / 'evaluation_findings.md').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
