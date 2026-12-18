# 七个 20,000 步端点的逐 episode 动作验证

分析时间：2026-11-13T19:37:54.450145+00:00。同一批 71 个保留 episodes、142 个固定窗口，CPU 分析，无新增训练或 rollout。

先将每个 episode 的两个窗口取平均，再比较方向。下表负百分比表示动作 loss 更低；不将这项离线指标换算为成功率。

| 方法 | 对照 | 动作 loss 相对变化 | 改善/退化 episodes | 改善/退化任务 |
|---|---|---|---|---|
| patch | baseline | +0.39% | 37/34 | 5/5 |
| relation | baseline | +43.88% | 5/66 | 0/10 |
| cross_view | baseline | +74.48% | 2/69 | 0/10 |
| temporal_stage | baseline | +8.49% | 14/57 | 1/9 |
| weighted | baseline | +0.62% | 34/37 | 4/6 |
| projected | baseline | +67.08% | 2/69 | 0/10 |
| relation | patch | +43.32% | 4/67 | 0/10 |
| cross_view | patch | +73.80% | 1/70 | 0/10 |
| temporal_stage | patch | +8.07% | 15/56 | 1/9 |
| weighted | patch | +0.23% | 30/41 | 2/8 |
| projected | patch | +66.44% | 2/69 | 0/10 |
| projected | cross_view | -4.24% | 64/7 | 10/0 |

投影候选与原跨视角使用相同教师、动作架构、辅助权重、数据和端点，主要训练差异为共享视频参数上的单向辅助梯度投影。动作 loss 的变化描述局部保护是否转化为离线拟合改善；不能直接说明 OOD 稳健性提高。

比较使用已完成训练后的开发诊断，尚未测量训练 seed 间方差，不作普遍显著性或单一因果解释。固定端点和 LIBERO-Plus 案例保持不变。

[逐 episode](validation_20000_episodes.csv) · [逐任务](validation_20000_tasks.csv) · [来源哈希](validation_20000_snapshot.json)
