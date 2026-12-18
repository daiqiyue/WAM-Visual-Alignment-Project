# 两组资格训练已完成，须审阅后决定主训练

两组各16更新和独立C0的512四窗口资格完成，全部恢复/无标签及loss-weight推理调用检查通过。224个共享video LoRA张量16步配对L2差0.00638745533，不是控制收益。

4训练窗口、20验证窗口/10held-out episodes；不是全308训练episodes或142窗主验证。均匀Theia指标可比较，两个权重不同的训练alignment标量不能直接排名。保留所有真实点。

本资格分配GPU4272秒，0新策略rollout。20k主训练不自动准入。

[实际曲线](qualification_learning/curves.png) · [全部数值与来源](qualification_learning/summary.json)。
