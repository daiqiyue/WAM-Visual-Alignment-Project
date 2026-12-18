# 完整原生基线配对

| 范围 | 新动作头 | 原生动作头 | 配对净差 |
|---|---:|---:|---:|
| Clean | 18/20 | 20/20 | -10.0 pp |
| OOD | 20/120 | 65/120 | -37.5 pp |
| Light Conditions | 15/40 | 32/40 | -42.5 pp |
| Background Textures | 1/40 | 12/40 | -27.5 pp |
| Sensor Noise | 4/40 | 21/40 | -42.5 pp |
| OOD among shared clean successes | 20/108 | 62/108 | -38.9 pp |

两套已训练策略使用完全相同的开发案例。最后一行只包含两个动作头都能在 clean 成功的任务和初始化。配对差异涉及动作头、输入层和训练设置。

[逐案例](matched_native_trials.csv) · [审核汇总](matched_native_comparison.json)
