# 两组第1000步：真实学习进展

这是固定5000步计划中的早期离线诊断；不据此改教师、权重、步数或挑选checkpoint。没有新的闭环/OOD结果。
两组均只训练clean LIBERO10，独立从共同v18410k及完整AdamW开始，发布C0曾见过libero_all。

| 设置 | 新保留步 | 动作FM | 连续动作MAE | 当前K/V KL |
|---|---:|---:|---:|---:|
| reference_control | 0 | 0.00303951125 | 0.012050627 | 2.39339147 |
| reference_control | 16 | 0.00305225341 | 0.0120366463 | 2.3932934 |
| reference_control | 1000 | 0.00306552156 | 0.0120388301 | 2.39358051 |
| reference_and_KV | 0 | 0.00303951125 | 0.012050627 | 2.39339147 |
| reference_and_KV | 16 | 0.00304834072 | 0.0120368632 | 2.39317589 |
| reference_and_KV | 1000 | 0.00308927119 | 0.0120720281 | 2.38426539 |

动作指标来自142窗口/71个独立validation episodes，K/V来自其中预锁20窗口/10episodes。MAE只衡量归一化后的前6个连续动作维度；不是物理距离、gripper误差或成功率。

实际训练覆盖：`{"reference_control": {"retained_updates": 1000, "distinct_episodes": 308, "distinct_windows": 1000, "trajectory_thirds": {"2": 334, "0": 337, "1": 329}, "validation_episodes_used": 0}, "reference_and_KV": {"retained_updates": 1000, "distinct_episodes": 308, "distinct_windows": 1000, "trajectory_thirds": {"2": 334, "0": 337, "1": 329}, "validation_episodes_used": 0}}`。噪声重复不是独立示范。

第1000步 aligned-control 配对差及描述性episode bootstrap：`{"action_fm": {"aligned_minus_control": 2.374963617217924e-05, "episodes": 71, "windows": 142, "descriptive_episode_bootstrap_95": [-1.9283815578399322e-05, 7.061910686209389e-05]}, "mae": {"aligned_minus_control": 3.319805686251685e-05, "episodes": 71, "windows": 142, "descriptive_episode_bootstrap_95": [-1.472564318890006e-05, 8.142146790548937e-05]}, "auxiliary": {"aligned_minus_control": -0.009315121173858642, "episodes": 10, "windows": 20, "descriptive_episode_bootstrap_95": [-0.01072414219379425, -0.00792194038629532]}}`。不是多seed显著性检验。

图中保留所有实际点，100点均值只辅助展示。训练KV在无监督对照中未计算，保持unavailable；验证video/reference损失没有实际测量，保持unavailable。

这三个早期验证点不能证明收敛或平台期，loss下降不能证明OOD控制收益。接下来仍按锁定计划训练到global15000并运行固定开发评测。
