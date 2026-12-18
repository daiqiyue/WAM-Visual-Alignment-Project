# 新原生接口评测入口：真实检查与执行资源

核对UTC 2026-11-18T08:38:17.137367+00:00。目前没有新20k模型成功率，也没有完成新的计分rollout。

已完成：140个既定开发案例及旧参考起点SHA锁定；CPU使用旧真实成功/520步失败fixture验证新结果检查器，并拒绝空成功值、错误checkpoint、RNG和counter。旧fixture不计为新方法结果。

H200首次GPU7155367在模型执行前失败：10个clean起点的外部/腕部图像、proprio和指令均逐位相同，但内部double物理状态SHA不同。独立GPU7155611保存前三个实际向量，最大差分别1.919e-14、5.316e-14、5.017e-17，时间相同；观察转换前后状态完全相同，同一H200节点重复结果一致。没有将它记为policy失败，也没有用容差绕过。

恢复GPU7155684使用旧参考对应的H100/8462Y+CPU，未改变科学/模型/动作/renderer/reset源代码。10个起点全部原严格字段相同，三组16步checkpoint全部336参数严格恢复（无metadata例外）、无teacher/readout推理、物理动作重复、IPC、counter/cache/RNG重置检查均通过；CPU已独立核实真实COMPLETED0:0。

这支持为旧精确起点参考固定评测资源。尚未分离具体CPU算术机制，不将该恢复说成新的方法贡献；旧v3/v4与本轮失败源码、日志、原始向量和协议均保留。训练仍在H200，评测资源使用[已核验H100规则](evaluation_resource_policy.json)。

三次GPU分配462+116+427=1005秒（0.2792GPU小时，含失败）。0新优化器更新、0新计分rollout；10次起点检查只执行既定10个warmup无策略动作。16步部署通过不准入20k模型，完整20k之后仍须逐模型重新严格恢复与部署检查。

计划最终对新none/current/future各140例，共420例；20clean+40光照+40背景+40sensor。全部是此前暴露的LIBERO10/Long开发子集，不称完整Plus或未见final；新共同基线为本轮none，不用旧H100训练结果冒充匹配对照。

[固定案例](case_manifest.json) · [CPU结果契约](CPU_contracts_completed.json) · [保留失败](initial_H200_probe_failure.json) · [数值最小复现](render_diagnostic_v1/completed.json) · [真实H100准入](resource_h100_v2/probe16_verified.json)。
