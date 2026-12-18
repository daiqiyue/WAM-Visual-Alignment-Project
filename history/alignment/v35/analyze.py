"""Summarize completed, read-only projection measurements and actual Slurm cost."""
import json
from pathlib import Path
from statistics import median
import subprocess

from v33.common import ROOT, now, sha, write

BASE = ROOT / 'alignment/v35'


def main():
    out = BASE / 'outputs/probe_attempt0'
    status = json.loads((out / 'status.json').read_text())
    assert status['status'] == 'completed' and status['observations'] == 40
    assert status['optimizer_updates'] == status['rollouts'] == 0
    plan = json.loads((BASE / 'probe_plan.json').read_text())
    assert status['plan_sha256'] == plan['identity_sha256']
    raw = subprocess.check_output(['sacct', '-j', str(status['job']), '-n', '-P',
        '--format=JobIDRaw,State,ExitCode,ElapsedRaw,AllocTRES'], text=True)
    accounting = [line.split('|') for line in raw.splitlines()
                  if line.split('|')[0] == status['job']]
    assert len(accounting) == 1 and accounting[0][1:3] == ['COMPLETED', '0:0'], accounting
    rows = [json.loads(line) for line in (out / 'observations.jsonl').read_text().splitlines()]
    assert len(rows) == 40 and len({(row['checkpoint_step'], row['index']) for row in rows}) == 40
    assert all(row['projection_extra_rng_draws'] == 0 for row in rows)
    assert all(check['parameters_unchanged'] for check in status['checks'])
    for path, expected in plan['sources'].items():
        assert sha(ROOT / path) == expected, path
    groups = {}
    for checkpoint in plan['checkpoints']:
        step = checkpoint['step']
        selected = [row for row in rows if row['checkpoint_step'] == step]
        assert [row['index'] for row in selected] == plan['training_indices']
        assert len({row['episode_index'] for row in selected}) == 20
        if checkpoint['path'] is not None:
            assert sha(checkpoint['path']) == checkpoint['sha256']
        groups[str(step)] = dict(observations=20,
            negative_before=sum(row['before']['dot'] < 0 for row in selected),
            negative_after_with_tolerance=sum(row['after']['dot'] < -1e-6 * max(1e-30,
                row['after']['action_norm'] * row['after']['objective_norm']) for row in selected),
            median_cosine_before=median(row['before']['cosine'] for row in selected),
            median_cosine_after=median(row['after']['cosine'] for row in selected),
            median_norm_ratio_before=median(row['before']['norm_ratio'] for row in selected),
            median_norm_ratio_after=median(row['after']['norm_ratio'] for row in selected),
            median_gradient_reconstruction_relative_error=median(
                row['vanilla_gradient_reconstruction_relative_error'] for row in selected),
            max_gradient_reconstruction_relative_error=max(
                row['vanilla_gradient_reconstruction_relative_error'] for row in selected))
    result = dict(utc=now(), status='completed', scope='read-only numerical qualification',
        groups=groups, unique_training_episodes=20, optimizer_updates=0, rollouts=0,
        scheduler=dict(job=status['job'], state=accounting[0][1], exit_code=accounting[0][2],
            elapsed_seconds=int(accounting[0][3]), allocated_tres=accounting[0][4]),
        gpu_hours=int(accounting[0][3]) / 3600,
        evidence={str(path): sha(path) for path in [BASE / 'probe_plan.json', BASE / 'cpu_checks.json',
            out / 'status.json', out / 'observations.jsonl', Path(__file__)]},
        training_status='not run', control_benefit='not measured')
    assert not (BASE / 'qualification.json').exists()
    write(BASE / 'qualification.json', result)
    lines = ['# 辅助梯度投影的实际数值检查', '',
        f'检查时间为 {result["utc"]}。', '',
        'C0 与跨视角 10,000 步 checkpoint 分别测量固定 20 个 clean 训练窗口，共 40 条记录，独立 episodes 数为 20。参数、checkpoint 和源代码哈希检查通过，优化更新与 rollout 均为零。', '',
        '| checkpoint | 投影前负方向窗口 | 投影后超出数值容差的负方向窗口 | 方向余弦中位数，前 / 后 | 辅助与动作梯度范数比，前 / 后 |',
        '|---|---|---|---|---|']
    for step, value in groups.items():
        lines.append(f'| {step} | {value["negative_before"]}/20 | '
            f'{value["negative_after_with_tolerance"]}/20 | '
            f'{value["median_cosine_before"]:.6f} / {value["median_cosine_after"]:.6f} | '
            f'{value["median_norm_ratio_before"]:.3f} / {value["median_norm_ratio_after"]:.3f} |')
    lines += ['', '梯度在共享视频 LoRA 的拼接参数向量上计算，辅助梯度已乘原跨视角权重。测量发生在全局裁剪与 AdamW 之前。', '',
        '独立求导后相加与原生总 loss 反向的相对重建误差完整保存在 qualification.json。后续训练实现使用原生总 loss 反向加投影差值，并需实际验证零修正等价性及保存恢复。', '',
        f'Slurm 作业 {status["job"]} 正常完成，分配 {result["scheduler"]["elapsed_seconds"]} GPU 秒，约 {result["gpu_hours"]:.3f} GPU 小时，包含加载与检查。', '',
        '本次结果证明固定训练窗口上的局部数值性质。完整新训练、验证目标变化和 LIBERO-Plus 控制收益仍待测量。原 v34 训练与预定评测继续执行。', '',
        '该单向规则借鉴 PCGrad 的冲突投影。[论文](https://arxiv.org/abs/2001.06782) · [官方实现](https://github.com/tianheyu927/PCGrad)', '']
    (BASE / 'findings.md').write_text('\n'.join(lines))
    write(BASE / 'STATUS.json', result)
    (BASE / 'STATUS.md').write_text('\n'.join(lines[:5]) + '\n\n完整记录见 findings.md 和 qualification.json。\n')
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
