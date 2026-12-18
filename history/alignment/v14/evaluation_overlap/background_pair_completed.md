# 两组背景模型：全部80条开发rollout已完成

Single training seed, exposed40-case development subset; not full LIBERO-Plus or a general significance claim

| 设置 | Clean | OOD | 光照 | 背景 | 传感器 |
|---|---:|---:|---:|---:|---:|
| 背景增强基线 | 9/10 (90.0%) | 18/30 (60.0%) | 9/10 (90.0%) | 5/10 (50.0%) | 4/10 (40.0%) |
| 背景增强＋读取对齐 | 9/10 (90.0%) | 17/30 (56.7%) | 9/10 (90.0%) | 5/10 (50.0%) | 3/10 (30.0%) |

| 对齐相对同背景基线 | 净差异 | 条件任务bootstrap95%区间 | 新增成功 | 失去成功 |
|---|---:|---|---|---|
| Clean | +0.00pp | [+0.00, +0.00]pp | 无 | 无 |
| OOD | -3.33pp | [-16.67, +10.00]pp | plus_case001, plus_case005 | plus_case011, plus_case013, plus_case026 |
| Light | +0.00pp | [+0.00, +0.00]pp | 无 | 无 |
| Background | +0.00pp | [-30.00, +30.00]pp | plus_case001 | plus_case013 |
| Sensor | -10.00pp | [-40.00, +20.00]pp | plus_case005 | plus_case011, plus_case026 |

80条实际case合同、40个配对起点/输入、counter、缓存、RNG及全部动作轨迹均核验通过，真实520步失败全部保留，0基础设施错误/重跑。光度基线仍在运行，不用空值冒充其成绩，也不提前声称背景增强相对光度基线的效果。

这是单seed、预先暴露的开发子集。区间不包含训练seed或未见扰动不确定性；误差下降和动作变化不是一般鲁棒性收益。其余40条仍按冻结计划运行，不能根据这里的结果改变训练或checkpoint。
