"""Read every predeclared saved validation point; do not execute checkpoints."""
import argparse
import datetime
import json
import os
from .run import BASE, HERE, gate, read, sha


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '' and os.environ.get('SLURM_JOB_ID')
    p = argparse.ArgumentParser(); p.add_argument('--phase', choices=['initial', 'final'], required=True); args = p.parse_args()
    training, plan = gate(); reference = read(HERE / 'summary.json')
    assert reference['plan_sha256'] == plan['identity_sha256']
    target = HERE / f'comparison_{args.phase}.json'; assert not target.exists()
    points = []; missing = []; sources = {}
    for mode in training['modes']:
        for step in plan['checkpoint_steps']:
            path = BASE / 'outputs/theia5000_attempt0' / mode / 'seed0' / f'validation_{step:05d}.json'
            if not path.exists():
                missing.append(dict(model=mode, step=step, status='not_yet_run')); continue
            value = read(path); assert value['windows'] == 20 and value['episodes'] == 10
            assert [r['sample'] for r in value['samples']] == plan['validation_samples']
            points.append(dict(model=mode, step=step, source=str(path), clean=value['mean_semantic_clean_loss'],
                               official_optical=value['mean_semantic_official_optical_loss'],
                               photometric=value['mean_semantic_photometric_loss'], background=value['mean_semantic_background_loss'],
                               clean_optical_half_mean=value['mean_semantic_loss']))
            sources[str(path)] = sha(path)
    if args.phase == 'final':
        assert not missing and len(points) == 14
    result = dict(status='completed_CPU_read_existing_validation_vs_target_priors', phase=args.phase,
                  CPU_job=os.environ['SLURM_JOB_ID'], checked_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  plan_sha256=plan['identity_sha256'], reference_summary_sha256=sha(HERE / 'summary.json'),
                  references=reference['references'], measured_points=points, unavailable_points=missing, validation_sources=sources,
                  new_GPU_jobs=0, new_rollouts=0, checkpoint_executions=0,
                  limits='Constant priors use training targets only. Task template has task identity; not an input-free control. Scores test auxiliary target fit, not policy information use, success, causal robustness or convergence.')
    target.write_text(json.dumps(result, indent=2) + '\n')
    lines = ['# 当前 Theia 对齐：与恒定预测参照比较', '', '这项CPU分析没有训练策略或再次编码教师。只用1987个train目标的单位方向平均构建参照，再在原20个validation目标上实测同一1−cos指标。每位置模板保留相机／patch位置；task模板还知道任务ID，不能称完全无输入预测。所有预测先转BF16再按FP32计算cos，与学生输出精度对应。',
             '', '| 参照 | 验证1−cos | External | Wrist |', '|---|---:|---:|---:|']
    for r in reference['references']:
        lines.append(f'| {r["reference"]} | {r["mean_loss"]:.6f} | {r["external_loss"]:.6f} | {r["wrist_loss"]:.6f} |')
    lines += ['', '| 模型 | 步数 | Clean | Optical | Photo | Background |', '|---|---:|---:|---:|---:|---:|']
    for r in points:
        lines.append(f'| {r["model"]} | {r["step"]} | {r["clean"]:.6f} | {r["official_optical"]:.6f} | {r["photometric"]:.6f} | {r["background"]:.6f} |')
    lines += ['', f'尚未实际保存的点数：{len(missing)}，具体见JSON，不插值、不以未来结果覆盖本快照。',
              '', '低于zero参考只说明超过零预测；低于全局均值、每相机均值、空间模板或task模板分别排除不同程度的静态先验解释。即使超过这些参考，也不能直接证明动作利用了额外语义，或OOD控制改善。',
              '', '这些参照没有进入actor、训练loss或checkpoint选择；不据此调整Theia权重、学习率或训练步数。独立验证episode不意味着开发评测物理初始化与训练示范独立。']
    (HERE / f'report_{args.phase}.md').write_text('\n'.join(lines) + '\n')
    print(json.dumps({k: v for k, v in result.items() if k not in ['validation_sources', 'measured_points', 'unavailable_points']}, indent=2))


if __name__ == '__main__':
    main()
