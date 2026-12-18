# 10,000 步验证的逐 episode 比较

记录时间为 2026-11-13T03:20:05.660014+00:00。

使用已有的 71 个独立保留 episodes、142 个固定窗口。每个 episode 的两个窗口先取平均。全部设置的窗口和任务顺序逐项匹配。该分析在查看学习曲线后进行，用于开发诊断。

| 分支 | 动作 loss 相对基线 | 高于基线 episodes | 高于基线任务 | 从 5,000 步改善的 episodes |
|---|---|---|---|---|
| baseline | +0.00% | 0/71 | 0/10 | 32/71 |
| patch | +0.57% | 41/71 | 5/10 | 25/71 |
| relation | +51.07% | 70/71 | 10/10 | 54/71 |
| cross_view | +74.66% | 68/71 | 10/10 | 6/71 |
| temporal_stage | +7.31% | 53/71 | 10/10 | 44/71 |
| weighted | +0.38% | 40/71 | 6/10 | 30/71 |

辅助目标从 5,000 步到 10,000 步的变化如下。各目标沿用原定义与量纲。

| 分支 | 动作 FM | 均匀 Theia cosine loss | 额外辅助目标 |
|---|---|---|---|
| baseline | +0.13% | unavailable | unavailable |
| patch | +0.60% | -16.42% | unavailable |
| relation | -8.82% | -16.49% | -9.56% |
| cross_view | +44.76% | -16.54% | -21.09% |
| temporal_stage | -7.63% | -8.51% | -15.18% |
| weighted | +0.87% | -16.84% | unavailable |

动作验证目标、辅助目标和闭环成功率分别记录。固定 20,000 步计划继续执行，控制效果等待直接 rollout。

原始验证文件与哈希保存在 validation_10000_snapshot.json，逐 episode 结果保存在 validation_10000_episodes.csv。新增训练更新和 rollout 均为零。
