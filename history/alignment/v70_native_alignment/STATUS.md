# 完成：冻结策略的教师读出预检（UTC 2026-11-18T06:04:10.220935+00:00）

completed：512训练窗口/308episodes的一次辅助头拟合；142验证窗口/71独立episodes；实际memory及video LoRA梯度、确定性CUDA和策略权重/动作不变检查。原GPU失败860秒和恢复390秒均保留。

not run：任何新策略优化、OOD rollout。未来读出并未一致优于重复当前真实教师，不声称未来控制收益。[证据](findings.md)。
