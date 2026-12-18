"""Independent CPU checks: source, scheduler, full checkpoint and raw fit metrics."""
import csv
import json
import math
import statistics
import subprocess
from pathlib import Path

import torch
from v33.common import ROOT, SHARED, digest, now, sha, write

BASE = ROOT / 'alignment/v76_bridge_fit_h200'


def measured(path, windows, episodes=None):
    data = json.loads(Path(path).read_text())
    samples = data['samples']
    assert len({r['sample'] for r in samples}) == windows
    if episodes is not None:
        assert len({r['sample'].split(':')[0] for r in samples}) == episodes
    for name in ('action_loss', 'representation_loss'):
        expected = statistics.mean(r[name] for r in samples)
        assert math.isclose(data['mean_' + name], expected, rel_tol=1e-12, abs_tol=1e-12)
        assert all(math.isfinite(r[name]) for r in samples)
    return data


def checkpoint(proof, condition, step, learning_rate, p):
    assert proof['retained_optimizer_updates'] == step
    assert proof['restoration']['passed'] and proof['restoration']['parameters_optimizer_RNG_nextupdate_exact']
    assert proof['restoration']['all_trainable_tensors'] == 336
    assert proof['deployment']['teacher_and_frozen_readout_removed_actions_exact']
    assert proof['frozen_readout_unchanged']
    assert sha(proof['checkpoint']) == proof['checkpoint_sha256']
    state = torch.load(proof['checkpoint'], map_location='cpu', weights_only=False)
    assert state['step'] == step and len(state['parameters']) == 336
    assert all(x.dtype == torch.float32 and bool(torch.isfinite(x).all()) for x in state['parameters'].values())
    assert sum(x.numel() for x in state['parameters'].values()) == 8160256
    assert state['initialization']['fit_probe_plan_sha256'] == p['identity_sha256']
    assert state['initialization']['fit_probe_condition'] == condition
    groups = state['optimizer']['param_groups']
    assert len(groups) == 2 and groups[0]['lr'] == 1e-5 and groups[1]['lr'] == learning_rate
    assert groups[0]['name'] == 'pretrained_video_action_lora' and groups[1]['name'] == 'new_bridge'
    assert len(groups[1]['params']) == 48 and len(groups[0]['params']) == 288
    for group in groups:
        assert group['betas'] == (.9, .95) and group['weight_decay'] == 1e-8
        assert all(int(state['optimizer']['state'][i]['step']) == step for i in group['params'])
    assert set(state['coverage']['windows']) == set(p['train_samples'].values())
    assert state['coverage']['unique_windows'] == 4 and state['coverage']['unique_episodes'] == 4
    assert set(state['coverage']['windows']) == set(proof['coverage']['windows'])
    return dict(checkpoint_sha256=proof['checkpoint_sha256'], FP32_tensors=336,
                optimizer_step=step, bridge_lr=learning_rate)


def main():
    torch.set_num_threads(1)
    p = json.loads((BASE / 'plan.json').read_text())
    assert p['identity_sha256'] == digest({k:v for k,v in p.items() if k!='identity_sha256'})
    for relative, expected in p['sources'].items():
        assert sha(ROOT / relative) == expected, relative
    receipt = json.loads((BASE / 'submission.json').read_text())
    job = str(receipt['GPU_job'])
    raw = subprocess.check_output(['sacct', '-X', '-n', '-P', '-j', job,
        '-o', 'JobIDRaw,State,ExitCode,ElapsedRaw,AllocTRES'], text=True)
    accounting = next(row.split('|') for row in raw.splitlines() if row.split('|')[0] == job)
    assert accounting[1:3] == ['COMPLETED', '0:0'], accounting
    pointer = json.loads((BASE / 'GPU_completed.json').read_text())
    assert sha(pointer['result']) == pointer['sha256']
    result = json.loads(Path(pointer['result']).read_text())
    assert result['status'] == 'completed' and result['plan_sha256'] == p['identity_sha256']
    assert result['resources']['job'] == job and 'H200' in result['resources']['hardware']
    assert result['native_C0_parity']['normalized_actions_bitexact']
    assert result['initial_trainables_sha256'] == p['common_initial_trainables_sha256']
    assert result['teacher_readout_not_policy_input'] and result['precision_and_gain_unchanged']
    assert result['no_main_runs_modified'] and result['new_scored_rollouts'] == 0
    assert result['timing']['gate_passed'] and not result['timing']['selection_uses_losses']
    out = Path(pointer['result']).parent
    initial_fit = measured(out / 'common_initial_fit.json', 4, 4)
    assert len(initial_fit['samples']) == 16
    initial_val = measured(out / 'common_initial_validation.json', 142, 71)
    train_keys = set(p['train_samples'].values())
    train_episodes = {k.split(':')[0] for k in train_keys}
    assert not train_episodes & {r['sample'].split(':')[0] for r in initial_val['samples']}
    smoke = json.loads(Path(result['smoke']).read_text())
    checks = {'smoke16': checkpoint(smoke['proof'], 'smoke16', 16, 1e-5, p)}
    assert len(smoke['updates']) == 16
    summaries, curves = [], []
    for condition in p['condition_order']:
        proof = result['conditions'][condition]
        checks[condition] = checkpoint(proof, condition, 512, p['bridge_learning_rates'][condition], p)
        directory = out / condition
        updates = [json.loads(s) for s in (directory / 'updates.jsonl').read_text().splitlines()]
        assert [r['step'] for r in updates] == list(range(1, 513))
        assert [r['sample'] for r in updates] == [p['train_samples'][str(p['train_indices'][i%4])] for i in range(512)]
        assert all(r['innovation_weight'] == 0 and r['alignment_weight'] == p['alignment_weight'] for r in updates)
        assert all(math.isfinite(r['grad_norm']) for r in updates)
        points = proof['fit_curve']
        assert [r['step'] for r in points] == [0, 128, 256, 512]
        assert points[0]['mean_representation_loss'] == initial_fit['mean_representation_loss']
        for point in points:
            if point['step']:
                actual = measured(directory / f"fit_{point['step']:05d}.json", 4, 4)
                assert len(actual['samples']) == 16
                assert set(r['sample'] for r in actual['samples']) == train_keys
                assert {(r['index'],r['noise_seed']) for r in actual['samples']} == {
                    (i,noise+i) for i in p['train_indices'] for noise in p['fit_check_noise_seeds']}
                assert actual['mean_action_loss'] == point['mean_action_loss']
                assert actual['mean_representation_loss'] == point['mean_representation_loss']
            curves.append(dict(condition=condition, step=point['step'],
                               action_loss=point['mean_action_loss'],
                               representation_loss=point['mean_representation_loss']))
        heldout = measured(directory / 'heldout_00512.json', 142, 71)
        assert [r['sample'] for r in heldout['samples']] == [r['sample'] for r in initial_val['samples']]
        fit_before, fit_after = initial_fit['mean_representation_loss'], points[-1]['mean_representation_loss']
        summaries.append(dict(condition=condition, bridge_lr=p['bridge_learning_rates'][condition],
            fit_auxiliary_initial=fit_before, fit_auxiliary_final=fit_after,
            fit_auxiliary_change_pct=100*(fit_after/fit_before-1),
            validation_auxiliary_initial=initial_val['mean_representation_loss'],
            validation_auxiliary_final=heldout['mean_representation_loss'],
            validation_auxiliary_change_pct=100*(heldout['mean_representation_loss']/initial_val['mean_representation_loss']-1),
            validation_action_initial=initial_val['mean_action_loss'],
            validation_action_final=heldout['mean_action_loss']))
    output = out.parent / 'results'
    output.mkdir(exist_ok=False)
    for name, rows in [('fit_curve.csv', curves), ('comparison.csv', summaries)]:
        with (output / name).open('x') as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    summary = dict(status='completed_GPU_CPU_verified', utc=now(), GPU_job=int(job),
        allocated_GPU_seconds=int(accounting[3]), allocation=accounting[4],
        summaries=summaries, checkpoint_checks=checks, plan_sha256=p['identity_sha256'],
        GPU_result_sha256=pointer['sha256'], new_scored_rollouts=0,
        retained_updates_per_fit_condition=512, smoke_retained_updates=16,
        actual_optimizer_update_executions=1046,
        limitations='Four train windows across four tasks, 128 repeated exposures/window/condition; '
        'new-noise fit checks are not independent demonstrations. 142 fixed windows/71 heldout episodes '
        'measure representation/action validation, not clean or OOD control. '
        'Bridge learning rate affects action and alignment jointly, not an isolated alignment-loss causal effect.')
    write(output / 'summary.json', summary)
    write(BASE / 'CPU_verified.json', dict(status='completed', utc=now(), summary=str(output/'summary.json'),
                                         summary_sha256=sha(output/'summary.json'), GPU_job=int(job)))
    if not (BASE / 'results').exists():
        (BASE / 'results').symlink_to(output, target_is_directory=True)
    write(BASE / 'status.json', dict(status='completed_GPU_CPU', GPU_job=int(job), new_scored_rollouts=0))
    lines = ['# 多层读取模块的小样本拟合检查', '',
        '完整H200 GPU更新/恢复、两组独立C0与独立CPU校验通过。只改新bridge学习率；其余设置固定。', '',
        '| bridge LR | 训练窗口新噪声辅助loss | 独立验证辅助loss | 独立验证动作FM |',
        '|---|---|---|---|']
    for row in summaries:
        lines.append(f"| {row['bridge_lr']:.0e} | {row['fit_auxiliary_initial']:.6f}→{row['fit_auxiliary_final']:.6f} ({row['fit_auxiliary_change_pct']:+.2f}%) | "
                     f"{row['validation_auxiliary_initial']:.6f}→{row['validation_auxiliary_final']:.6f} ({row['validation_auxiliary_change_pct']:+.2f}%) | "
                     f"{row['validation_action_initial']:.6f}→{row['validation_action_final']:.6f} |")
    lines += ['', summary['limitations'], '',
        '没有新闭环成功率，不能把拟合改善当作OOD收益。没有改正在运行的v72三组。',
        '任何后续扩大训练需要同优化器的无对齐对照；本作业不自动提交主训练或评测。']
    (BASE / 'findings.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(summary))


if __name__ == '__main__':
    main()
