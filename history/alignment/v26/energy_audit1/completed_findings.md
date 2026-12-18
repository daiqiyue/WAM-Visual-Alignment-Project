# 匹配能量补查已完成：不支持据此增加“防坍缩”训练

GPU6947801 COMPLETED、实际714秒（0.19833 GPU小时）；CPU6947802 COMPLETED、19秒。7个固定端点全部通过，6个已保存checkpoint各336参数精确恢复，7端点的参数值/版本、模块模式、hook、grad buffers及RNG检查通过。C0与Covariance1000/2500已有5项协方差聚合量共15项精确复现。

没有新增训练、动作预测、策略rollout或数据渲染。原20验证窗口/10episode、四条件，560个相关前向记录及4480逐memory统计不是560或4480个独立示范。全部逐窗口/逐层指标已保存。

## 实际比较

相同2500步的clean输入：

| 指标 | Covariance vs Aug | Covariance vs Uniform |
|---|---:|---:|
| covariance_energy | -13.740% | +5.828% |
| mean_channel_variance | -14.003% | +1.847% |
| participation_proxy | -14.022% | -1.950% |

增强、Uniform、Covariance在早期都有能量下降。2500步时，Covariance能量1,626,228.49，反而高于Uniform的1,536,677.39；通道方差也略高，参与度proxy仅约低1.95%。所以不能把Covariance自己的能量下降直接解释为该目标独有的表示坍缩。

这也不证明任意形式的坍缩不存在：这些是二阶标量，不是语义信息量、精确秩或动作效用。相对增强的下降仍然存在，但相对匹配的另一对齐基线不独特。不同参照回答不同问题，不能只保留相对增强的一列。

在另一个已完成的3500步原始曲线中，Covariance能量已从2000步低点回升到2,176,312.09，接近初始2,166,172.41。该补查清单在查看3500曲线前锁定，仍保留全部0/1000/2500端点；没有补测其他方法的3500能量，不能声称它们在3500也相同或回升。

## 下一项执行决定

不根据早期能量下降新增variance-floor loss、重做归一化或修改融合结构。本补查不能证明鲁棒性；原独立C0协方差5000训练继续原计划，完成后仍须严格40开发rollout与142窗口验证。新模型控制成功率目前unavailable，整体目标仍未达到。

完整计划SHA：ffe7135d21f8f46e12f827ad633219419edbdda1b03ef93a248990618457d44c。GPU补查费用独立记录，不重复计入已经完成的DANN衰减11710秒，也不把旧参考费用重算。

[全部原始表和验收](evidence/admission.json)；[逐窗口](evidence/per_window.csv)；[逐层](evidence/per_layer.csv)；[全部对照](evidence/matched_contrasts.csv)；[图](evidence/statistics.png)；[原始3500曲线](../monitoring/revision1/evidence/milestone03500/midpoint_findings_zh.md)。
