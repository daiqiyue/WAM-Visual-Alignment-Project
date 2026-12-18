# 投影候选的实际学习曲线

生成时间为 2026-11-13T18:54:11.100406+00:00。

实际记录 20,000 次更新，16,596 次触发投影修正，占 83.0%。原始训练点完整保留，100 步均值仅用于辅助展示。

所有验证点均来自相同的 71 个保留 episodes、142 个固定窗口。缺少的历史控制点保持缺失。发布 C0 见过 libero_all，本轮后训练仅使用 clean LIBERO-10。

| 设置 | 最近验证步数 | 动作 FM | Theia cosine loss | 额外辅助 loss |
|---|---|---|---|---|
| projected | 20000 | 0.007174 | 0.276625 | 0.356782 |
| baseline | 20000 | 0.004293 | unavailable | unavailable |
| patch | 20000 | 0.004310 | 0.279202 | unavailable |
| cross_view | 20000 | 0.007491 | 0.276112 | 0.354076 |

这些指标衡量目标拟合与局部训练行为。固定端点的直接闭环结果仍需评测。

[训练曲线](learning_progress/learning_curves.png) · [共同验证曲线](learning_progress/validation_comparison.png) · [全部验证数值](learning_progress/validation_142.csv)
