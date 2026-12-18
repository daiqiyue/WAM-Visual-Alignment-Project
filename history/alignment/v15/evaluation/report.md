# v15：光度增强＋读取对齐的实际闭环结果

One seed, fixed exposed40 development cases; adaptive after v14; not full LIBERO-Plus

| 设置 | Clean | OOD | Light | Background | Sensor |
|---|---:|---:|---:|---:|---:|
| native_photometric | 10/10 (100.0%) | 19/30 (63.3%) | 9/10 (90.0%) | 6/10 (60.0%) | 4/10 (40.0%) |
| native_background_aug | 9/10 (90.0%) | 18/30 (60.0%) | 9/10 (90.0%) | 5/10 (50.0%) | 4/10 (40.0%) |
| native_background_readout | 9/10 (90.0%) | 17/30 (56.7%) | 9/10 (90.0%) | 5/10 (50.0%) | 3/10 (30.0%) |
| native_photometric_readout | 9/10 (90.0%) | 17/30 (56.7%) | 8/10 (80.0%) | 6/10 (60.0%) | 3/10 (30.0%) |

仅D为新增40rollout，A/B/C共120条复用v14。全部固定2000步、独立C0初始化；同起点及随机规则配对，后续状态自然分歧。

本实验在查看v14开发结果后制定，不能当作未见测试；一个seed和40个固定开发起点不足以宣称普遍显著性。学习到对齐目标或loss下降不等于鲁棒性提高。

逐案例、配对收益与损失均保留在by_case.csv和paired_cases.csv；未因真实520步失败重跑。不包含新增人类录像审阅。
