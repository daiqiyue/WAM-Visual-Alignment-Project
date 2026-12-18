# 未来V-JEPA2对齐：5000步已有学习记录

只分析已生成日志；没有新GPU前向、更新或rollout。checkpoint保存仍以主作业回执为准。

实际训练aux为绝对目标和变化目标各自的 `SmoothL1(beta=1) + (1 - cosine)` 之和，再由训练总目标乘lambda=0.1。下方的MSE是单独的读出诊断，不是把实际训练loss改写成MSE。变化量cosine没有在共同验证指标中单独保存，保持unavailable，不能由总loss反推。

| 完整验证步数 | 动作FM | 自身对齐目标 |
|---|---:|---:|
| 0 | 0.004338924 | 2.663460 |
| 1000 | 0.004343644 | 2.036920 |
| 5000 | 0.004304935 | 1.851044 |

三个完整点均为同142窗口/71独立clean验证episodes；short20点另列CSV，不混作同一曲线。仅有三个完整端点，不称已经收敛。

| 时段/相机 | 1000：绝对MSE/零state | 5000：绝对MSE/零state | 5000：变化MSE/零变化 |
|---|---:|---:|---:|
| near/external | 0.993574 | 0.928497 | 1.023991 |
| near/wrist | 0.994387 | 0.951781 | 1.010159 |
| far/external | 0.994202 | 0.927092 | 1.019520 |
| far/wrist | 0.993486 | 0.954629 | 1.000370 |

绝对特征读出在独立验证上比1000步更好；5000步相对零state输入的MSE好约4.5%–7.3%。但全部四项delta预测MSE仍未胜过恒预测零变化。可以说部分绝对表示目标在进步，不能把aux下降全部当作未来动态学习，也不能称已经转化为控制收益。零state读出仍有训练过的query/偏置/空间先验，不是整个policy没有视觉；置零会改变输入分布，此差距本身也不能排除状态均值/固定偏置贡献，尚未隔离跨样本的信息量。MSE未胜零变化不能替代尚未单独记录的方向指标，也不能当作整个状态没有动态信息。

实际训练覆盖308个episodes/4877个不同窗口，5000更新中4849个窗口有至少一组有效未来教师目标。无效目标窗口的aux零值保留，训练100步分箱同时给all与valid-only均值，避免把padding/无效目标零值当作学会。

本分析不选择checkpoint、不启动续训或新方法；固定5000端点仍需完成恢复、全部三臂CPU核验和预锁clean检查。OOD尚未运行，净控制收益未知。

后续已核实future GPU7164003 COMPLETED0:0，5000完整FP32 optimizer/RNG checkpoint及同Runtime参数/optimizer/RNG/动作读回通过；三臂独立CPU仍待current完成。H100分配8406秒，含staging、验证、容量扫描和保存；教师计数按实际各验证文件before/after差值分离：训练86568 clips/907.447 recorded encoding seconds，验证10548 clips/110.526秒。记录的encoding_seconds不包括所有取数/预处理成本，也不是总训练GPU-hours。详见teacher_cost.json，不能将总teacher计数直接当纯训练费用。

[实际来源及全部验证点](completed.json) · [训练原始标量](training_raw.csv) · [验证原始点](validation_objectives.csv) · [全部目标与简单参照](validation_readouts.csv)。
