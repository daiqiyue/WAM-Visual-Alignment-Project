# 共同4000步验证与有限拟合诊断入口

UTC 2026-11-18T12:36:14.273074+00:00。上一目标轮为progress：新增三组读出CPU归约、检查共同起点/续段边界、导出原始曲线；本轮继续实际4k验证，并已提交由弱拟合证据支持的独立、单因素小样本检查。没有延长失败32-token分支，未改现有三组科学配置。

| 分支 | 4000动作FM | 自身辅助loss | 辅助相对共同起点 |
|---|---:|---:|---:|
| none | 0.00432595 | 0.00000000 | — |
| current | 0.00431098 | 0.59117861 | -0.0509% |
| future | 0.00431945 | 0.49499701 | -0.0574% |

固定142窗/71独立episode，动作FM依然接近C0。辅助变化很小，不支持训练充分或鲁棒性收益。原始2592项reader/时间/相机/指标全部保留，8reader不是独立实验：[读出结果](/path/to/shared/assets/cosmos_visual_alignment/v73_native_evaluation/progress/20261118T123141271417Z/readout_analysis/findings.md)。

本轮锁定v76：固定4个clean训练窗，新bridge LR1e-5/1e-3各独立重置C0，其余LoRA LR、教师、原动作头、层、lambda、原生784、精度与gain固定。先完整16步smoke、精确恢复、去教师部署及实测预算门槛，然后才各512步和142窗独立验证。4窗多噪声检查不是独立验证示范；改变bridge LR也会影响动作学习，若后续扩大必须有同优化器无对齐对照。

实际GPU7157872已提交，最近Slurm为PENDING Priority；CPU7157873依赖等待。v76真实更新0、结果unavailable，不能以脚本或排队当拟合通过。[方案](../../v76_bridge_fit/README.md)。原主GPU7157287/7157236/7157180已独立核实仍RUNNING。

Shared最近完整扫描383.985GB/400GB；新诊断预留1GB，后续主端点/视频仍逐次检查，旧结果保留。C0见过libero_all，后训练仅cleanLIBERO10，无Plus图像/增强/扰动算子输入训练。

新计分rollout仍0，clean/OOD为空，目标未达成。主实验保留既定20k/组和420暴露开发案例，GPU/CPU终点核验后才评测。没有自动延长到50k。

[动作/视频曲线](/path/to/shared/assets/cosmos_visual_alignment/v73_native_evaluation/progress/20261118T123141271417Z/main_losses.png) · [辅助曲线](/path/to/shared/assets/cosmos_visual_alignment/v73_native_evaluation/progress/20261118T123141271417Z/alignment_losses.png)。原始训练点和有效值100步均值保留，验证点不插值。
