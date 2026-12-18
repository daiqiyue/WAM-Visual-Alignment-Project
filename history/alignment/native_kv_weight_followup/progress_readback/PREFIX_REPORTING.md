# 只读连续开发前缀汇总

已实际执行`--through-shard 1`及`--through-shard 2`：分别40和60条已审核的新rollout（clean20加OOD20/40）。四组模型使用相同案例顺序、protocol和锁定checkpoint；第一前缀所有计数/逐例得失与先前独立readback完全一致。

入口：`CUDA_VISIBLE_DEVICES="" python -B alignment/native_kv_weight_followup/progress_readback/summarize_fixed_prefix.py --through-shard 2`。

只读取已完成的连续shard0..K；缺失证明会直接失败，不能跳过不利案例。输出独立时间戳目录，不覆盖原结果。0模型/仿真调用、0更新、0新rollout；实际费用由sacct读取，失败reset371秒包括在内而不计策略失败，所选前缀以外的分片费用不冒充已完成前缀费用。

[20个OOD真实汇总](fixed_prefix_OOD020_20261124T120620Z/findings.md) · [40个OOD真实汇总](fixed_prefix_OOD040_20261124T121325Z/findings.md)。每份结果含实际输入SHA、执行源码快照、逐案例CSV和逐GPU计费原始输出。
