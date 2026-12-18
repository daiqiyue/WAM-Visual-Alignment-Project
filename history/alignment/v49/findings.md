# 冻结DINOv3 patch的同状态视觉敏感性

复用v4旧开发集30对精确同状态RGB，10任务×3扰动，每对5个相关时刻/2相机。没有重新渲染或策略rollout，没有训练更新。

| 扰动 | patch cosine | 绝对误差/clean动态 | 增量误差/同一clean动态 | 增量误差更小的任务 |
|---|---:|---:|---:|---:|
| Light Conditions | 0.9616 | 1.5089 | 0.8106 | 10/10 |
| Background Textures | 0.8304 | 3.4153 | 0.8527 | 10/10 |
| Sensor Noise | 0.8375 | 3.3333 | 1.4009 | 10/10 |

两种误差使用同一个clean真实时间变化范数归一化。零clean变化的delta指标记unavailable；原始行和缺失数保留。绝对/增量cosine目标不同，不能直接按数值横向排名。top20仅由clean变化选择，不称对象前景分割。

这些是特征敏感性描述，不是语义准确率、动作收益或因果证明；teacher更稳定也不保证策略使用了信息。本报告不自动触发新训练，Plus图像与特征全部隔离于训练cache。

[图](probe_results/teacher_sensitivity.png) · [全部300行](probe_results/measurements.csv) · [按任务](probe_results/per_task.csv) · [完整统计/费用](probe_results/summary.json)
