# 三组同结构ARPS-Cosmos开发结果

| Model | Clean | Light | Background | Sensor | OOD |
|---|---|---|---|---|---|
| none | 25.0% (5/20) | 15.0% (6/40) | 0.0% (0/40) | 10.0% (4/40) | 8.3% (10/120) |
| current | 60.0% (12/20) | 20.0% (8/40) | 2.5% (1/40) | 27.5% (11/40) | 16.7% (20/120) |
| future | 50.0% (10/20) | 2.5% (1/40) | 0.0% (0/40) | 32.5% (13/40) | 11.7% (14/120) |

一个训练seed、已暴露的Long/10对应开发子集，不是完整或未见LIBERO-Plus。动作创新量加权为0；旧结果不改。先看future相对current/none的全部配对得失，不从loss下降推断控制收益。

[全部逐案例/录像](results/rollouts.csv) · [配对](results/paired_cases.json) · [实际成本/延迟/来源](results/summary.json)
