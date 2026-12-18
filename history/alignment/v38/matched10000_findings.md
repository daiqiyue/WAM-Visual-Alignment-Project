# 同预算10k：完整随机动作头与Theia

相同142固定验证窗/71 held-out episodes：无对齐FM0.111954，Theia0.112142（+0.17%）；Theia较低41、较高30个episodes。辅助cosine loss从5k的0.423291降到10k的0.351179。

动作拟合基本相当，辅助目标仍有验证进展；没有新控制收益证据。保持原20k计划，15k段7083232已RUNNING，不根据这些值同时调整学习率/教师/损失。

[原始配对统计](matched10000.json) · [实际曲线](training_curves.md)
