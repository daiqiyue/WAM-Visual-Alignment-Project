# 完整随机多层动作头：50k闭环比较

| 方法 | Clean | 光照 | 背景 | 传感器 | OOD |
|---|---|---|---|---|---|
| scratch_baseline | 80.0% (8/10) | 50.0% (5/10) | 10.0% (1/10) | 20.0% (2/10) | 26.7% (8/30) |
| full_head_theia | 80.0% (8/10) | 30.0% (3/10) | 0.0% (0/10) | 10.0% (1/10) | 13.3% (4/30) |

一个seed、已暴露的LIBERO-10/Long视觉开发子集。教师仅训练时监督，推理移除仅监督使用的projector；不以此声明普遍显著收益。所有真实step-limit失败保留。

[全部80案例/录像](results/rollouts.csv) · [配对得失](results/paired_cases.json) · [完整证据](results/summary.json)
