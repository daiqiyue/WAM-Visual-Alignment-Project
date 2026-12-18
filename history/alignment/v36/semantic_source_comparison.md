# 在线教师与蒸馏当前特征：直接配对比较

预先固定40案例、同为5000步、一个训练seed。复用已完成的160条评测，新增rollout为0。

| 类别 | 在线Theia | 蒸馏输入 | 在线获益 | 在线损失 | 净差 |
|---|---|---|---|---|---|
| Clean | 10/10 | 10/10 | 0 | 0 | +0.0pp |
| Light Conditions | 7/10 | 8/10 | 0 | 1 | -10.0pp |
| Background Textures | 5/10 | 3/10 | 2 | 0 | +20.0pp |
| Sensor Noise | 5/10 | 4/10 | 2 | 1 | +10.0pp |
| OOD | 17/30 | 15/30 | 4 | 2 | +6.7pp |

逐案例获益和损失均保存在JSON/CSV，不只展示正向案例。

在线Theia保留当前RGB编码器，蒸馏输入保留小projector。比较包含特征来源和在线计算差异，不能归因于单一loss；动作发生变化或对齐loss下降不等于控制收益。

每个任务/类别只有一个初始化；这是已暴露的LIBERO-10/Long视觉开发子集，不是完整LIBERO-Plus，不支持普遍显著性结论。

[逐案例配对与成本](results/semantic_source_comparison.json) · [CSV](results/semantic_source_comparison.csv)
