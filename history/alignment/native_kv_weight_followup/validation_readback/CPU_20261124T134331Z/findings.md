# 固定 clean 验证集的逐 episode 配对检查

142 个相同窗口、71 个 episode，每个 episode 两个窗口；只读取已有记录。比较共同起点10k与锁定15k终点，不选择最优 checkpoint。

| 比较（候选减对照） | 指标 | 均值相对变化 | 误差增加/减少的episode | 均值差95% episode重采样区间 |
|---|---|---:|---:|---:|
| weight_01_minus_weight_001 | action_fm | +2.378% | 52/19 | [2.69851e-05, 0.000125139] |
| weight_01_minus_weight_001 | mae | +2.740% | 58/13 | [0.000222364, 0.0004366] |
| weight_01_minus_weight_001 | first_four | +2.508% | 54/17 | [0.000173692, 0.000432468] |
| weight_01_minus_matched_native | action_fm | +2.365% | 50/21 | [1.42691e-05, 0.000137003] |
| weight_01_minus_matched_native | mae | +2.688% | 53/18 | [0.000206083, 0.000437006] |
| weight_01_minus_matched_native | first_four | +2.731% | 51/20 | [0.000179726, 0.000478261] |
| weight_01_minus_common_10k | action_fm | +4.642% | 55/16 | [6.96877e-05, 0.000231573] |
| weight_01_minus_common_10k | mae | +2.777% | 51/20 | [0.000210559, 0.000455731] |
| weight_01_minus_common_10k | first_four | +2.725% | 50/21 | [0.00016859, 0.000491614] |
| weight_001_minus_matched_native | action_fm | -0.013% | 35/36 | [-1.93798e-05, 1.72269e-05] |
| weight_001_minus_matched_native | mae | -0.050% | 32/39 | [-4.46438e-05, 3.32929e-05] |
| weight_001_minus_matched_native | first_four | +0.218% | 35/36 | [-2.85107e-05, 8.32869e-05] |
| weight_001_minus_common_10k | action_fm | +2.211% | 46/25 | [2.60245e-05, 0.000119903] |
| weight_001_minus_common_10k | mae | +0.036% | 37/34 | [-5.01021e-05, 5.977e-05] |
| weight_001_minus_common_10k | first_four | +0.212% | 40/31 | [-4.76322e-05, 9.75347e-05] |
| matched_native_minus_common_10k | action_fm | +2.225% | 52/19 | [3.24423e-05, 0.000112616] |
| matched_native_minus_common_10k | mae | +0.086% | 32/39 | [-3.92532e-05, 6.13654e-05] |
| matched_native_minus_common_10k | first_four | -0.006% | 33/38 | [-6.81737e-05, 6.55367e-05] |

正差表示该动作验证误差增加。区间只描述固定任务内这些验证episode的重采样；不代表不同训练seed、不代表新任务，也不是闭环成功率的区间。辅助目标是否更接近与动作误差、OOD控制收益必须分别判断。

本分析不使用OOD输入，不新增训练/模型推理/仿真，不改变当前固定评测和checkpoint。后续决定仍等待完整140条开发评测；不能凭本表宣称控制因果或普遍显著性。

[全部逐窗口差值](paired_windows.csv) · [精确数值与来源](summary.json)。
