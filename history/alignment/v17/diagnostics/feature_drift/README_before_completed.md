# 固定旧checkpoint的表示漂移诊断

CPU6897891已完成2秒并审核既有权重哈希、完整20窗口清单和源码；单H100 GPU6897892已实际RUNNING。尚无诊断结论，不计为完成。

只读v16两个seed0模型，预先固定0/1000/5000三状态和独立10episode的20原验证窗口。比较clean、原官方光学输入、原背景验证输入，全部使用原900+i未来Gaussian噪声。没有真实未来进入特征前向，也没有生成额外闭环轨迹。

测量八个实际动作memory相对自身clean目标与原始C0 H17参照的误差/余弦/RMS，并按当前/未来latent组及外部/腕部拆分；记录实际BF16 memory与raw H17的差值和不同元素比例。C0参照仅20个H17张量暂存CPU RAM，全部多层hidden states不写磁盘。单个未来latent组涵盖RGB2/4/6/8，不把它误称为单个未来RGB帧。

要求240个已有验证memory误差逐项精确重现；达不到则记录诊断失败，不解释策略结果。保存14,400条标量记录，重复reader和时间/视角不是新增独立示范。小残差、漂移或余弦变化本身不证明有害、坍缩、未来作用或控制因果；诊断不改精度、权重、gate、归一化或policy。

这是额外诊断GPU费用，需在最终v17成本中单列。冻结evaluation/report.py原cohort账目只覆盖2个smoke＋4训练＋4评测，不包含此独立GPU6897892；不能把该字段误称本轮所有费用。新训练0、新rollout0。四个v17固定5000训练和160开发DAG均不改；140预留仍未运行。

入口plan.json、jobs.json、CPU_preflight.json、status.json；成功后summary.json及共享存储measurements.csv。当前成功率与诊断数值保持为空。
