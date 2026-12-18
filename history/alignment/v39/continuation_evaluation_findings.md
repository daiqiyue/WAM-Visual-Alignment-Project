# 动作必经768维P：同结构20k闭环比较

| 方法 | Clean | 光照 | 背景 | 传感器 | OOD |
|---|---|---|---|---|---|
| semantic_control | 0.0% (0/10) | 0.0% (0/10) | 0.0% (0/10) | 0.0% (0/10) | 0.0% (0/30) |
| semantic_theia | 20.0% (2/10) | 0.0% (0/10) | 0.0% (0/10) | 0.0% (0/10) | 0.0% (0/30) |

一个seed、已暴露的LIBERO-10/Long视觉开发子集。教师仅训练时监督，推理两组都保留P；不以此声明普遍显著收益。所有真实step-limit失败保留。

[全部80案例/录像](continuation_results/rollouts.csv) · [配对得失](continuation_results/paired_cases.json) · [完整证据](continuation_results/summary.json)
