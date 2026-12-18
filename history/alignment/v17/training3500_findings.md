# v17：三 seed 的真实 3,500 步进展

四个新模型已真实完成 3,500 次更新、固定验证和锁定 checkpoint 保存，原定 5,000 步继续。CPU 作业 6898836 已完成（110 秒），检查了六个同阶段 checkpoint 的 336 个可训练张量有限、初始化和计划绑定；seed0 的旧记录只读复用。完整的训练后恢复审核仍待 5,000 步完成。

下表为 memory 对齐相对同 seed 增强对照的验证误差变化，负值表示误差较低。它们来自固定的 20 个验证窗口／10 个 episode，不是闭环成功率。

| Seed | Clean 动作 FM | 官方光学动作 FM | 光度动作 FM | 背景动作 FM | 光学 memory 误差 | 视频 FM |
|---|---:|---:|---:|---:|---:|---:|
| 0 | +0.365% | -1.116% | -2.315% | -4.426% | -21.309% | -0.003% |
| 1 | -0.039% | -0.821% | -2.945% | -3.613% | -21.059% | +0.067% |
| 2 | -0.335% | -1.219% | -1.340% | -5.717% | -22.665% | +0.026% |

三个 seed 在此点均有较低的光学、背景和光度动作误差，以及较低的 memory 对齐误差。Clean 的差异接近零且方向混合；较早阶段的混合结果全部保留。绝对验证曲线仍在改善，不能据相对差距宣布过拟合、平台期、充分收敛或控制收益。

各模型实际完成 3500 次动作更新，3403 次有效视频 FM，覆盖 1987 个不同窗口／308 个训练 episode。六组样本顺序和增强记录完全一致；后续重访不是新示范。原 71 个独立验证 episode 继续排除于训练。

3,500 是事前固定的验证点；本点的额外 instrumentation 记录通过 RNG 未变和模块训练模式恢复检查。无新 GPU 测试或 rollout。两张图已由 AI 实际查看，human review=0，原始 CSV 和来源哈希均保留。

决定：保持固定 C0、八层残差读取、动作结构、教师范围、LR 和 loss 权重，完成 5,000 步恢复门槛与已锁定的 160 条新增开发评测。旧 seed0 的 80 条有效结果复用。新增成功率仍为空；140 条预留评测未提交，不自动延长训练。

额外旧 checkpoint 表示诊断的 290 GPU 秒在主模型 cohort 之外单列；最终费用只加一次。

[动作验证曲线](/path/to/shared/assets/cosmos_visual_alignment/figures/v17_seed_replication/actual_03500/validation_action_loss.png)
[对齐与视频曲线](/path/to/shared/assets/cosmos_visual_alignment/figures/v17_seed_replication/actual_03500/validation_alignment_loss.png)

[原始证据](monitoring/actual_03500/summary.json) · [逐 seed 与覆盖计算](monitoring/actual_03500/findings.json)
