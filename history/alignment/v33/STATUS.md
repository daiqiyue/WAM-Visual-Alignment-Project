# v33 本轮实验已完成

三个方法均已独立完成 2,000 步训练，五个设置共 700 条有效 rollout 已完成并独立核验。Clean 均为 20/20。OOD 无对齐 65/120、Theia 对照 61/120、关系蒸馏 60/120、跨视角 63/120、时间阶段 59/120。当前结果未提供超越无对齐对照的收益证据。共享目录占用约 194.18 GB，低于 400 GB 上限。本轮分配 GPU 时间为 23.59 小时。

- completed · 三个 2,000 步训练、308 train episodes/1,987 windows、参数与损失精确恢复。
- completed · 五个模型各 140 条有效闭环评测，全部状态、初始输入、动作与 RNG 轨迹核验通过。
- completed · 成功率图、训练曲线、逐案例配对表、GPU 费用与文件哈希。
- failed and preserved · 原跨视角硬匹配 smoke，以及三个评测基础设施失败记录。跨视角修正版和对应恢复作业均完成。

[报告](REPORT.md) · [结果](results/summary.json) · [核验](completion.json)
