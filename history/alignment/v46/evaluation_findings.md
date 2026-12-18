# 动作必经768维P：同结构50k闭环比较

| 方法 | Clean | 光照 | 背景 | 传感器 | OOD |
|---|---|---|---|---|---|
| semantic_control | 60.0% (6/10) | 50.0% (5/10) | 10.0% (1/10) | 20.0% (2/10) | 26.7% (8/30) |
| semantic_theia | 10.0% (1/10) | 40.0% (4/10) | 0.0% (0/10) | 10.0% (1/10) | 16.7% (5/30) |

一个seed、已暴露的LIBERO-10/Long视觉开发子集。教师仅训练时监督，推理两组都保留P；不以此声明普遍显著收益。所有真实step-limit失败保留。

[全部80案例/录像](evaluation_results/rollouts.csv) · [配对得失](evaluation_results/paired_cases.json) · [完整证据](evaluation_results/summary.json)
