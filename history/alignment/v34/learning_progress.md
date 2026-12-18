# 实际学习进展

生成时间为 2026-11-13T21:16:51.852005+00:00。

训练曲线保留实际原始点，100 步移动平均用于辅助阅读。验证曲线统一采用 71 个保留 episodes 的 142 个固定窗口。历史 20 窗验证单独保存在 legacy_validation.json。

| 分支 | 累计实际日志步数 | 本轮新增日志步数 | 最近 142 窗验证动作 loss |
|---|---|---|---|
| No alignment | 20000 | 18000 | 0.004293 |
| Theia patch | 20000 | 18000 | 0.004310 |
| Patch relations | 20000 | 18000 | 0.006177 |
| Cross-view | 20000 | 18000 | 0.007491 |
| Temporal stages | 20000 | 18000 | 0.004658 |
| Action-weighted Theia | 20000 | 20000 | 0.004320 |

不同方法的额外辅助损失具有各自量纲。加权分支另行保存优化所用的加权损失与共同的均匀 Theia 读出损失。无效未来窗口对应的视频损失保持缺失。

当前图表反映目标拟合进展。OOD 控制效果需要固定端点的直接闭环评测。

[训练曲线](learning_progress/learning_curves.png) · [共同验证曲线](learning_progress/validation_comparison.png) · [全部验证数值](learning_progress/validation_142.csv)
