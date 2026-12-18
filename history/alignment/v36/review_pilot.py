"""Review both locked pilots together before spending on development rollouts."""
import json
import math
import subprocess

from v33.common import ROOT, digest, now, sha, write

BASE = ROOT / 'alignment/v36'


def accounting(jobs):
    ids = {str(value) for value in jobs.values()}
    raw = subprocess.check_output(['sacct', '-j', ','.join(sorted(ids)), '-n', '-P',
        '--format=JobIDRaw,State,ExitCode,ElapsedRaw'], text=True, timeout=60)
    result = {p[0]: dict(state=p[1], exit_code=p[2], seconds=int(p[3]))
              for line in raw.splitlines() if (p := line.split('|'))[0] in ids}
    assert set(result) == ids
    return result


def main():
    assert not (BASE / 'pilot_review.json').exists(), 'Preserve a completed review'
    jobs = json.loads((BASE / 'jobs.json').read_text())
    roles = ['online_current_pilot5000', 'distilled_current_pilot5000', 'inference_probe']
    scheduler = accounting({role: jobs[role] for role in roles})
    assert all(s['state'] == 'COMPLETED' and s['exit_code'] == '0:0' for s in scheduler.values())
    probe = json.loads((BASE / 'inference_probe_result.json').read_text())
    assert probe['status'] == 'completed' and probe['rollouts'] == probe['optimizer_updates'] == 0
    for source in ['online_current', 'distilled_current']:
        assert probe['sources'][source]['training_inference_actions_exact']
        assert probe['sources'][source]['IPC']['passed']
    training = json.loads((BASE / 'training_plan.json').read_text())
    assert training['identity_sha256'] == digest({k: v for k, v in training.items() if k != 'identity_sha256'})
    for relative, expected in training['sources'].items():
        assert sha(ROOT / relative) == expected, relative
    results, evidence, validation_keys = {}, {}, None
    for source in ['online_current', 'distilled_current']:
        out = BASE / 'outputs' / f'{source}_pilot5000_attempt0/warm_theia/seed0'
        status = json.loads((out / 'status.json').read_text())
        assert status['status'] == 'completed' and status['updates_completed'] == 5000
        assert status['resume_test']['passed'] and status['resume_test']['parameter_max_abs_difference'] == 0
        assert status['inference_test']['exact_repeat']
        assert status['inference_test']['routing'] == list(range(8)) * 4
        assert json.loads((out / 'all_state_restore.json').read_text())['passed']
        assert json.loads((out / 'initial_prefix_exact.json').read_text())['passed']
        contract = json.loads((out / 'input_contract.json').read_text())
        assert contract['current_only_RGB_but_future_noise_slots']
        assert contract['action_path_accepts_only_current_observation']
        assert contract['GT_future_allowed_only_in_teacher_and_video_loss']
        rows = [json.loads(line) for line in (out / 'updates.jsonl').read_text().splitlines()]
        assert [r['step'] for r in rows] == list(range(1, 5001))
        assert all(math.isfinite(r[k]) for r in rows for k in
                   ['action_loss', 'alignment_loss', 'grad_norm', 'readout_gradient_norm'])
        assert all(r['readout_gradient_norm'] > 0 for r in rows)
        values = {}
        for step in [0, 1000, 2000, 2500, 3000, 4000, 5000]:
            path = out / f'validation_{step:05d}.json'
            value = json.loads(path.read_text())
            assert value['windows'] == 142 and value['episodes'] == 71
            keys = [(r['task_index'], r['sample']) for r in value['samples']]
            if validation_keys is None:
                validation_keys = keys
            assert keys == validation_keys
            assert all(math.isfinite(value[k]) for k in ['mean_action_loss', 'mean_alignment_loss'])
            values[step] = {k: value[k] for k in ['mean_action_loss', 'mean_alignment_loss']}
            evidence[str(path.relative_to(ROOT))] = sha(path)
        initial, final = values[0]['mean_action_loss'], values[5000]['mean_action_loss']
        job = scheduler[str(jobs[source + '_pilot5000'])]
        results[source] = dict(updates=5000, train_episodes=len({r['episode_index'] for r in rows}),
            distinct_train_windows=len({r['sample'] for r in rows}),
            allocated_GPU_hours=job['seconds'] / 3600,
            median_update_seconds=sorted(r['seconds'] for r in rows)[len(rows) // 2],
            peak_recorded_allocated_bytes=max(r['peak_allocated_bytes'] for r in rows),
            validation=values, final_vs_initial_action_percent=100 * (final / initial - 1),
            catastrophic_validation_regression=final > max(.1, 10 * initial),
            checkpoint=str(out / 'step_05000_locked.pt'), endpoint_prelocked=True,
            trainable_readout_action_gradient_nonzero=True)
        for name in ['status.json', 'updates.jsonl', 'all_state_restore.json', 'initial_prefix_exact.json',
                     'input_contract.json', 'coverage.json', 'protocol.json']:
            evidence[str((out / name).relative_to(ROOT))] = sha(out / name)
    # This is a numerical-validity gate, not selection for a favorable OOD result.
    decision = ('diagnose_numerical_regression' if any(r['catastrophic_validation_regression'] for r in results.values())
                else 'run_prelocked_development')
    result = dict(utc=now(), status='completed', decision=decision, results=results,
        evidence_sha256=evidence, scheduler=scheduler, script_sha256=sha(__file__),
        inference_probe_sha256=sha(BASE / 'inference_probe_result.json'),
        endpoint_selection='fixed5000 for both; no best-validation or OOD checkpoint selection',
        no_automatic_training_extension=True, new_rollouts=0,
        interpretation='loss/gradient improvements alone do not establish control robustness')
    write(BASE / 'pilot_review.json', result)
    text = ['# 5000步共同审阅', '', f'实际决定：{decision}。两支同时审阅，端点均预先固定5000。', '',
            '| 来源 | 验证动作loss：0步→5000步 | 验证对齐loss：0步→5000步 | 训练episodes/窗口 | GPU小时 |',
            '|---|---|---|---|---|']
    for source, value in results.items():
        first, last = value['validation'][0], value['validation'][5000]
        text.append(f'| {source} | {first["mean_action_loss"]:.6f}→{last["mean_action_loss"]:.6f} | '
            f'{first["mean_alignment_loss"]:.6f}→{last["mean_alignment_loss"]:.6f} | '
            f'{value["train_episodes"]}/{value["distinct_train_windows"]} | {value["allocated_GPU_hours"]:.3f} |')
    text += ['', '这些指标仅证明数值行为和拟合。闭环收益尚未测量，不自动延长训练。预案对两支和两个同预算控制使用同一40个已暴露开发案例。',
             '', '[完整审阅和原始证据哈希](pilot_review.json)', '']
    (BASE / 'pilot_review.md').write_text('\n'.join(text))
    print(json.dumps(dict(decision=decision, results=results)), flush=True)


if __name__ == '__main__':
    main()
