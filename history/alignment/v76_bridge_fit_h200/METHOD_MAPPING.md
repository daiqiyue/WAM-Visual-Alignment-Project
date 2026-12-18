# 同一拟合诊断，改用空余H200资源

两个固定条件、4个clean训练窗、先16步smoke/恢复后各512更新的科学方案与原v76完全相同。仅将两条件一起从仍排队的L40S移到H200。原GPU7157872及CPU7157873均经Slurm确认PENDING后取消，ElapsedRaw=0，没有执行或删除训练结果。运行中的v72三组不改。

原始[方案](../v76_bridge_fit/plan.json)和[取消回执](../v76_bridge_fit/resource_migration_before_execution.json)保留。新旧probe/CPU verifier在去掉命名空间、输出路径及资源型号/账户差异后AST完全一致；全部科学字段逐项相等，见[CPU等价检查](resource_equivalence_CPU.json)。

H200池真实可用资源已核实，账户ece、QoS coe-ice、分区coe-gpu；3h预留符合限制。新bridge LR1e-5和1e-3，动作/视频LoRA LR1e-5、教师/lambda/层/动作head/784接口/精度/gain不变。两个条件均独立C0。原L40S完整backward仍未验证，本轮不声称已验证。

状态见[status.json](status.json)，实际作业[submission.json](submission.json)。只有GPU/CPU核验均通过才报告结果；不自动扩大训练或提交闭环评测，不把小样本拟合当OOD收益。checkpoint/asset写Shared，全目录400GB cap，旧结果保留。
