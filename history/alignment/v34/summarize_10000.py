"""Summarize completed 10k checkpoints and separately record continuation status."""
import json
from pathlib import Path

from .common import BASE, ROOT, load_plan, now, sha, write
from .submit_ready import ARMS


def main():
    plan = load_plan('training_plan.json')
    destination = BASE / 'all_10000_milestone.json'
    assert not destination.exists(), destination
    jobs = json.loads((BASE / 'jobs.json').read_text())
    assert not any(key.startswith('eval_') for key in jobs), 'Endpoint evaluations have already been submitted'
    earlier = json.loads((BASE / 'all_5000_milestone.json').read_text())
    current_status = json.loads((BASE / 'STATUS.json').read_text())
    verified = {}
    for arm in ARMS:
        completion_path = BASE / 'verification' / f'{arm}_10000_completed.json'
        continuation_path = BASE / 'verification' / f'{arm}_10000_continuation.json'
        complete = json.loads(completion_path.read_text())
        assert complete['status'] == 'completed'
        assert complete['plan_sha256'] == plan['identity_sha256']
        assert complete['optimizer_updates'] == 10000
        assert complete['train_episodes'] == 308 and complete['distinct_training_windows'] == 9452
        assert complete['exact_common_sampler'] and not complete['train_validation_overlap']
        assert complete['selected_equals_restore_tested_latest'] and complete['independent_common_C0']
        assert complete['trainable_parameters_finite'] and complete['native_inference_exact_repeat']
        assert complete['within_job_restore_passed']
        evidence_paths = [completion_path]
        if continuation_path.exists():
            continued = json.loads(continuation_path.read_text())
            assert continued['status'] == 'completed'
            assert continued['plan_sha256'] == plan['identity_sha256']
            assert continued['optimizer_updates'] == 10000
            assert continued['validation142_exact'] and continued['next_update_exact']
            assert continued['next_update_step'] == 10001
            assert complete['checkpoint_sha256'] == continued['checkpoint_sha256']
            evidence_paths.append(continuation_path)
        else:
            next_segment = next(item for item in current_status['methods'][arm]['segments']
                                if item['stop'] == 15000)
            continued = dict(status='not yet verified', next_segment=next_segment,
                             status_snapshot_utc=current_status['updated_utc'])
        verified[arm] = dict(checkpoint=complete['checkpoint'], checkpoint_sha256=complete['checkpoint_sha256'],
            validation_10000=complete['validation'], validation_5000=earlier['arms'][arm]['validation'],
            scheduler=complete['scheduler'], cross_job_restore=continued,
            evidence={str(path): sha(path) for path in evidence_paths})
    storage = json.loads((BASE / 'storage_usage.jsonl').read_text().splitlines()[-1])
    continued_arms = [arm for arm, item in verified.items() if item['cross_job_restore']['status'] == 'completed']
    pending_arms = [arm for arm in ARMS if arm not in continued_arms]
    result = dict(utc=now(), status='completed', scope='all six 10000-update checkpoints',
        plan_sha256=plan['identity_sha256'],
        script_sha256=sha(Path(__file__)), train_episodes=308, distinct_training_windows=9452,
        validation_episodes=71, validation_windows=142, arms=verified,
        shared_storage_snapshot=storage, next_prelocked_endpoint=20000,
        cross_job_verified_arms=continued_arms, cross_job_unverified_arms=pending_arms,
        new_rollouts=0, planned_endpoint_rollouts=840, evaluation_status='not run')
    write(destination, result)
    labels = dict(baseline='无对齐基线', patch='均匀 Theia', relation='关系蒸馏',
        cross_view='跨视角对齐', temporal_stage='时间阶段对齐', weighted='动作敏感度加权 Theia')
    baseline = verified['baseline']['validation_10000']['mean_action_loss']
    lines = ['# 六个分支完成共同 10,000 步', '', f'核验时间为 {result["utc"]}。', '',
        '六个分支均已完成 10,000 次优化器更新，Slurm 终态全部为 COMPLETED，退出码为 0。所有分支覆盖相同的 308 个 clean LIBERO-10 训练 episodes、9,452 个不同窗口，逐步采样次序一致。验证使用独立的 71 个 episodes、142 个固定窗口。', '',
        '锁定 checkpoint 与经过恢复测试的 latest 在参数、优化器、RNG、数据覆盖和初始化上逐项一致。参数均为有限值，原生 8×7 动作输出重复测试通过。', '',
        f'{len(continued_arms)} 个后续作业已完成跨作业恢复核验。恢复后的 142 窗验证逐项相同，第 10,001 次实际更新的样本、动作 loss、Theia 对齐 loss、视频 loss 和梯度范数均精确复现保存时的下一步检查。', '',
        '## 固定验证集', '',
        '| 设置 | 5,000 步动作 FM loss | 10,000 步动作 FM loss | 相对 10,000 步基线 | Theia cosine loss |',
        '|---|---|---|---|---|']
    for arm in ARMS:
        current = verified[arm]['validation_10000']
        previous = verified[arm]['validation_5000']
        change = 100 * (current['mean_action_loss'] / baseline - 1)
        alignment = f'{current["mean_alignment_loss"]:.6f}' if 'mean_alignment_loss' in current else '目标未设置'
        lines.append(f'| {labels[arm]} | {previous["mean_action_loss"]:.9f} | '
            f'{current["mean_action_loss"]:.9f} | {change:+.2f}% | {alignment} |')
    if pending_arms:
        pending_labels = '、'.join(labels[arm] for arm in pending_arms)
        lines += ['', f'{pending_labels}的后续作业尚未完成跨作业恢复核验，实际调度状态保存在 JSON 中。该分支的 10,000 步训练、段内恢复和动作推理检查已经通过。']
    lines += ['', '关系蒸馏和时间阶段的动作验证 loss 从 5,000 步继续下降。跨视角分支的辅助目标继续改善，同时动作验证 loss 升高。均匀与加权 Theia 的动作验证 loss 仍接近无对齐基线。', '',
        '当前数值衡量验证目标拟合。固定 20,000 步端点继续执行，新的闭环控制收益仍待实测。表中 Theia 指标统一使用均匀 patch 评价，加权分支实际优化的加权 loss 另存于训练日志。各辅助目标具有各自的定义与量纲。', '',
        '## 执行与资源', '',
        '旧登录节点自动衔接进程退出后，独立 CPU 作业 6998732 已接管，后续 GPU 提交和真实恢复更新已验证。原训练、评测协议与源码快照保留。', '',
        '根据均匀 Theia 的实测完整训练段吞吐，后续单段申请调整为 4 小时，留出加载、验证和保存时间。', '',
        f'共享目录最近一次完整扫描为 {storage["used_bytes"] / 1e9:.3f} GB，扫描时间为 {storage["utc"]}，上限为 400 GB。', '',
        '发布 C0 见过 libero_all。本轮后训练只使用 clean LIBERO-10。计划中的 840 条闭环评测来自已暴露的 LIBERO-Plus 视觉扰动开发清单，每个模型为 20 条 clean 和 120 条 OOD，目前为 not run。', '',
        f'[全部核验与来源]({ROOT}/alignment/v34/all_10000_milestone.json) · '
        f'[完整学习曲线]({ROOT}/alignment/v34/learning_progress.md) · '
        f'[执行恢复]({ROOT}/alignment/v34/controller_recovery.md) · '
        f'[最新状态]({ROOT}/alignment/v34/STATUS.md)', '']
    (BASE / 'all_10000_milestone.md').write_text('\n'.join(lines))
    print(json.dumps(dict(status='completed', optimizer_updates=10000, arms=ARMS,
        validation={arm: item['validation_10000'] for arm, item in verified.items()})), flush=True)


if __name__ == '__main__':
    main()
