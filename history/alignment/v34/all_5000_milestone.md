# 六个分支的共同 5,000 步结果

核验时间为 2026-11-13T00:25:48.484963+00:00。

六个分支均完成 5,000 次优化器更新。所有分支覆盖相同的 308 个 clean LIBERO-10 训练 episodes、4,877 个不同窗口，逐步采样次序一致。独立的 71 个验证 episodes 包含 142 个固定窗口。

本次 CPU 核验逐项比较锁定 checkpoint 与经过恢复测试的 latest 参数、优化器、RNG 和数据覆盖。六者全部相同，参数均为有限值，原生 8×7 动作输出的重复推理检查通过。

| 设置 | 动作 FM 验证 loss | Theia patch 验证 loss | 额外辅助验证 loss |
|---|---|---|---|
| 无对齐 | 0.004298 | unavailable | unavailable |
| Theia patch | 0.004302 | 0.377592 | unavailable |
| 关系蒸馏 | 0.007131 | 0.374946 | 0.034431 |
| 跨视角 | 0.005193 | 0.376572 | 0.519103 |
| 时间阶段 | 0.005000 | 0.711224 | 2.293572 |
| 动作敏感度加权 Theia | 0.004283 | 0.387649 | unavailable |

额外辅助目标具有各自的量纲。加权 Theia 的共同验证读出使用均匀 patch loss，优化所用加权损失另见训练曲线。

当前结果用于检查训练和验证目标。固定 20,000 步端点继续训练，新的 LIBERO-Plus 成功率待该端点的直接闭环评测。发布 C0 曾见过 libero_all，本轮后训练只使用 clean LIBERO-10。

[逐项证据](/path/to/Conv_AI/alignment/v34/all_5000_milestone.json) · [实时进度](/path/to/Conv_AI/alignment/v34/STATUS.md) · [完整学习曲线](/path/to/Conv_AI/alignment/v34/learning_progress.md)

## 跨作业继续训练的实测复现

六个后续作业都已实际产生超过 5,000 步的更新。每个新进程在恢复后重新计算的 142 窗验证记录，与旧进程的 5,000 步记录完全一致。实际第 5,001 步的样本、动作损失、对齐损失、视频损失和总梯度范数，也与旧进程保存的下一步恢复测试逐项相同。

[跨作业恢复证据](/path/to/Conv_AI/alignment/v34/common_5000_resume_check.json)
