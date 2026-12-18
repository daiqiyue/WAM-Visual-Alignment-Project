# 20,000 步训练后的验证进展

分析时间：2026-11-13T19:31:17.469398+00:00。读取既有日志，新增训练、GPU 计算和 rollout 均为零。

七个模型使用完全相同的 71 个保留 episodes、142 个固定验证窗口。区间统一为 10k→20k、15k→20k、19k→20k，分析没有改变预锁定的 20k 评测端点。

下表负百分比表示 loss 下降；episode 数以两个窗口的均值比较，不能将窗口或检查点当作独立示范。

| 设置 | 动作 loss 10k→20k | 动作 loss 15k→20k | 动作 loss 19k→20k | 15k→20k 改善/退化 episodes |
|---|---|---|---|---|
| baseline | -0.24% | -0.32% | -0.36% | 37/34 |
| patch | -0.42% | +0.02% | -0.46% | 35/36 |
| relation | -4.99% | -0.10% | -1.85% | 32/39 |
| cross_view | -0.34% | +2.26% | +1.58% | 34/37 |
| temporal_stage | +0.86% | +2.36% | -0.83% | 28/43 |
| weighted | -0.00% | +0.26% | -1.05% | 30/41 |
| projected | +1.61% | +2.27% | +0.22% | 38/33 |

| 设置 | 目标 | 15k→20k loss 变化 | 19k→20k loss 变化 |
|---|---|---|---|
| patch | alignment_loss | -4.34% | -0.67% |
| relation | alignment_loss | -4.19% | -0.64% |
| relation | auxiliary_loss | -7.11% | -0.90% |
| cross_view | alignment_loss | -4.67% | -0.79% |
| cross_view | auxiliary_loss | -5.32% | -1.07% |
| temporal_stage | alignment_loss | -7.65% | -1.52% |
| temporal_stage | auxiliary_loss | -3.67% | -1.08% |
| weighted | alignment_loss | -4.44% | -0.70% |
| projected | alignment_loss | -4.64% | -0.77% |
| projected | auxiliary_loss | -5.32% | -1.00% |

从已有数据看，视觉目标在后期仍有进展，不能称为完全收敛；动作验证拟合缺少一致的后期改善。两者需要分开判断。关系蒸馏的动作 loss 从 10k 到 20k 下降约 5%，最后 5k 的净变化却接近零；跨视角与阶段方法最后 5k 的动作 loss 反而略升。这些描述不构成严格的平台期检验。

这些数值分别回答动作拟合与视觉目标在后期是否仍变化。它们不证明已达到最优，也不能替代闭环评测。辅助目标之间量纲不同，不按数值横向排名；本表缺失项保持 unavailable。

是否继续该路线以固定端点的完整 clean/OOD 配对控制结果为依据。仅因辅助 loss 继续下降，不自动加步数；本次未启动续训，也未启动新融合架构。

[全部原始验证点](validation_all_seven.csv) · [逐区间与 episode 计数](late_progress.csv) · [来源哈希](training_sufficiency_20000.json) · [既有六分支曲线](../v34/learning_progress.md) · [投影候选曲线](learning_progress.md)
