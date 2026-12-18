# 同架构完整随机动作头：Theia与无对齐20k闭环

40条Theia开发rollout全部完成，复用相同40案例的v37完整随机无对齐结果。两者相同C0/actor初始化、层、动作/视频目标、clean数据和更新预算；Theia额外教师/P仅在训练监督使用。

| 设置 | Clean | 光照 | 背景 | 传感器 | OOD |
|---|---|---|---|---|---|
| scratch_baseline | 50.0% (5/10) | 40.0% (4/10) | 0.0% (0/10) | 10.0% (1/10) | 16.7% (5/30) |
| full_head_theia | 40.0% (4/10) | 10.0% (1/10) | 0.0% (0/10) | 10.0% (1/10) | 6.7% (2/30) |

一个seed、每任务/类别一个起点、已暴露LIBERO-10/Long视觉开发子集；不能据此确认普遍稳定或显著收益。起点物理/RGB及RNG规则逐案核对，执行后的状态自然分歧。真实失败保留，没有以成功率过滤案例或选checkpoint。

[逐案例与录像](results/rollouts.csv) · [配对获益/退化](results/paired_cases.json) · [训练曲线](training_curves.md) · [实际成本和证据](results/summary.json)
